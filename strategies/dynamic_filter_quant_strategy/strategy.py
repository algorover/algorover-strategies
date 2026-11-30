from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-filter-quant-strategy"


def _stop_hit(side: int, avg_entry_price: float | None, high: float, low: float,
              stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed."""
    if side == 0:
        return False
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicFilterQuantStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sampling_period: PositiveInt = 100
    range_multiplier: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 300
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class _Ema:
    """Track a Pine-style EMA seeded by its first available input."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value += alpha * (value - self.value)
        return self.value

    def reset(self) -> None:
        self.value = None


class _DynamicRangeFilter:
    """Evaluate the source nested-EMA range filter and alternating signals."""

    def __init__(self, sampling_period: int, range_multiplier: float) -> None:
        self.sampling_period = sampling_period
        self.range_multiplier = range_multiplier
        self._average_range = _Ema(sampling_period)
        self._smooth_range = _Ema(sampling_period * 2 - 1)
        self._previous_close: float | None = None
        self._filter: float | None = None
        self._direction = 0
        self._condition_state = 0

    def update(self, close: float) -> tuple[bool, bool] | None:
        """Return ``(long_signal, short_signal)`` once two closes exist."""
        if self._previous_close is None:
            self._previous_close = close
            self._filter = close
            return None

        price_change = abs(close - self._previous_close)
        average_range = self._average_range.update(price_change)
        smooth_range = self._smooth_range.update(average_range) * self.range_multiplier

        previous_filter = self._filter
        assert previous_filter is not None
        current_filter = previous_filter
        if close > previous_filter:
            current_filter = previous_filter if close - smooth_range < previous_filter else close - smooth_range
        elif close + smooth_range > previous_filter:
            current_filter = previous_filter
        else:
            current_filter = close + smooth_range
        self._filter = current_filter

        if current_filter > previous_filter:
            self._direction = self._direction + 1 if self._direction > 0 else 1
        elif current_filter < previous_filter:
            self._direction = self._direction - 1 if self._direction < 0 else -1

        previous_close = self._previous_close
        self._previous_close = close
        long_condition = (
            close > current_filter
            and close != previous_close
            and self._direction > 0
        )
        short_condition = (
            close < current_filter
            and close != previous_close
            and self._direction < 0
        )
        previous_state = self._condition_state
        if long_condition:
            self._condition_state = 1
        elif short_condition:
            self._condition_state = -1

        return (
            long_condition and previous_state == -1,
            short_condition and previous_state == 1,
        )

    def reset(self) -> None:
        self._average_range.reset()
        self._smooth_range.reset()
        self._previous_close = None
        self._filter = None
        self._direction = 0
        self._condition_state = 0


class DynamicFilterQuantStrategy(Strategy):
    """Bidirectional daily range-filter port of FMZ strategy 436480.

    The source enters on a range-condition change and reverses on the opposite
    condition. The source defines no stop-loss or take-profit order.

    Managed runtime: the legacy fixed 1 ETH order is replaced by one position
    sized by ``capital_fraction_decision`` against the Runtime exposure
    snapshot. Reversals close reduce-only first and open the new side only once
    flat with no pending orders. An added ``stop_loss_pct`` stop from the
    actual average fill latches a reduce-only exit until flat with no orders.
    """

    def __init__(self, config: DynamicFilterQuantStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._filter = _DynamicRangeFilter(
            sampling_period=int(config.sampling_period),
            range_multiplier=float(config.range_multiplier),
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
            self._filter.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._filter.update(bar.close.as_double())
        close = bar.close.as_double()
        self._last_close = close
        current_side = self._current_side()
        if self._exit_pending or self._stop_required(bar, current_side):
            self._latch_risk_exit(current_side)
            return
        if signals is None or self._has_pending():
            return
        long_signal, short_signal = signals
        if long_signal:
            self._reverse_or_enter(1, current_side, close)
        elif short_signal:
            self._reverse_or_enter(-1, current_side, close)
        elif current_side == 0 and self._pending_reversal != 0:
            # The reversal close filled while another order was still pending.
            target = self._pending_reversal
            self._pending_reversal = 0
            self._open(target, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, target: int, price: float) -> None:
        """Submit one managed opening market order from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target > 0 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _latch_risk_exit(self, current_side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if current_side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_required(self, bar: Bar, current_side: int) -> bool:
        if current_side == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(current_side, avg, bar.high.as_double(), bar.low.as_double(),
                         float(self.config.stop_loss_pct))

    def _reverse_or_enter(self, target: int, current_side: int, price: float) -> None:
        """Close the opposite side reduce-only first; open only once actually flat."""
        if current_side == target:
            return
        if current_side != 0:
            self.cancel_all_orders(self.config.instrument_id)
            self._pending_reversal = target
            self._last_close = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._open(target, self._last_close)

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
        self._filter.reset()
