from __future__ import annotations

import math
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

PriceSource = Literal["close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"]

STRATEGY_SLUG = "ravi-fx-fisher"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class WeightedMovingAverage:
    """Pine-compatible linearly weighted moving average."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._values: list[float] = []
        self._weight_sum = period * (period + 1) / 2

    def update(self, value: float) -> None:
        self._values.append(value)
        if len(self._values) > self.period:
            self._values.pop(0)
        if len(self._values) == self.period:
            self.value = sum(
                weight * item for weight, item in enumerate(self._values, start=1)
            ) / self._weight_sum

    def reset(self) -> None:
        self.value = None
        self._values.clear()


class WilderAtr:
    """True range smoothed with Pine's Wilder RMA seed and recurrence."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class RaviFxFisherSignal:
    """Compute the FMZ RAVI-FX-Fisher value from completed bars."""

    def __init__(self, fast_period: int, slow_period: int) -> None:
        if fast_period < 1 or slow_period < 1:
            raise ValueError("periods must be positive")
        self.fast_wma = WeightedMovingAverage(fast_period)
        self.slow_wma = WeightedMovingAverage(slow_period)
        self.fast_atr = WilderAtr(fast_period)
        self.slow_atr = WilderAtr(slow_period)
        self.value: float | None = None

    def update(self, *, source: float, high: float, low: float, close: float) -> None:
        self.fast_wma.update(source)
        self.slow_wma.update(source)
        self.fast_atr.update(high, low, close)
        self.slow_atr.update(high, low, close)
        values = (
            self.fast_wma.value,
            self.slow_wma.value,
            self.fast_atr.value,
            self.slow_atr.value,
        )
        if any(value is None for value in values):
            return
        fast_wma, slow_wma, fast_atr, slow_atr = values
        assert fast_wma is not None
        assert slow_wma is not None
        assert fast_atr is not None
        assert slow_atr is not None
        if slow_wma == 0.0 or slow_atr == 0.0:
            self.value = None
            return
        ravi = 100.0 * (fast_wma - slow_wma) * fast_atr / slow_wma / slow_atr
        self.value = math.tanh(ravi)

    def reset(self) -> None:
        self.fast_wma.reset()
        self.slow_wma.reset()
        self.fast_atr.reset()
        self.slow_atr.reset()
        self.value = None


class RaviFxFisherConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    source: PriceSource = "close"
    fast_period: PositiveInt = 4
    slow_period: PositiveInt = 49
    trigger: float = 0.07
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42


class RaviFxFisher(Strategy):
    """Long/short RAVI-FX-Fisher strategy migrated from FMZ 369392.

    The trigger is retained because it is an FMZ input, although the source only
    plots it and switches direction strictly at a Fisher value of zero.

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` 0.3 of initial capital x leverage 1 replaces the
    account-balance ``notional_fraction`` 0.3). A reversal closes the old side
    reduce-only first and opens the new side only once flat with nothing
    pending. Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it, or a position without an average entry (e.g. after a
    restart), cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RaviFxFisherConfig) -> None:
        super().__init__(config)
        if config.trigger < 0.0:
            raise ValueError("trigger must be non-negative")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.source not in {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}:
            raise ValueError("unsupported price source")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = RaviFxFisherSignal(
            fast_period=int(config.fast_period),
            slow_period=int(config.slow_period),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        self._signal.update(
            source=self._source_value(bar),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not trade:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (
            (is_long or is_short) and self._stop_required(bar, 1 if is_long else -1)
        ):
            self._latch_exit()
            return
        if self._signal.value is None or self._has_pending():
            return

        should_be_long = self._signal.value >= 0.0
        close = bar.close.as_double()
        if should_be_long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._submit_entry_order(OrderSide.BUY, close)
        elif not should_be_long and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._submit_entry_order(OrderSide.SELL, close)

    def _source_value(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = self.config.source
        if source == "open":
            return open_price
        if source == "high":
            return high
        if source == "low":
            return low
        if source == "hl2":
            return (high + low) / 2.0
        if source == "hlc3":
            return (high + low + close) / 3.0
        if source == "hlcc4":
            return (high + low + 2.0 * close) / 4.0
        if source == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry_order(self, side: OrderSide, price: float) -> bool:
        """Size one opening order through the managed decision, then submit it."""
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; the new side opens only once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open a deferred entry only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._submit_entry_order(side, price)

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _stop_required(self, bar: Bar, side: int) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
