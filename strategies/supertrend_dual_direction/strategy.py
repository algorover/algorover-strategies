from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-dual-direction"


class _PineAtr:
    """Reproduce Pine v4 ATR selection between Wilder RMA and SMA."""

    def __init__(self, period: int, use_wilder: bool) -> None:
        self.period = period
        self.use_wilder = use_wilder
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        self.true_ranges.append(true_range)
        if len(self.true_ranges) < self.period:
            return None
        if self.value is None or not self.use_wilder:
            self.value = sum(self.true_ranges) / self.period
        else:
            self.value = (
                self.value * (self.period - 1) + true_range
            ) / self.period
        return self.value

    def reset(self) -> None:
        self.true_ranges.clear()
        self.value = None
        self.previous_close = None


class _DualDirectionSupertrend:
    """Track the source bands and return ``(trend, buy, sell)`` per bar."""

    def __init__(self, period: int, multiplier: float, use_wilder: bool) -> None:
        self.atr = _PineAtr(period, use_wilder)
        self.multiplier = multiplier
        self.upper: float | None = None
        self.lower: float | None = None
        self.previous_close: float | None = None
        self.trend = 1

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[int, bool, bool] | None:
        prior_close = self.previous_close
        prior_upper = self.upper
        prior_lower = self.lower
        prior_trend = self.trend
        atr = self.atr.update(high, low, close)
        self.previous_close = close
        if atr is None:
            return None

        midpoint = (high + low) / 2.0
        upper = midpoint - self.multiplier * atr
        lower = midpoint + self.multiplier * atr
        if prior_close is not None and prior_upper is not None:
            if prior_close > prior_upper:
                upper = max(upper, prior_upper)
        if prior_close is not None and prior_lower is not None:
            if prior_close < prior_lower:
                lower = min(lower, prior_lower)

        trend = prior_trend
        if prior_lower is not None and prior_trend == -1 and close > prior_lower:
            trend = 1
        elif prior_upper is not None and prior_trend == 1 and close < prior_upper:
            trend = -1
        self.upper = upper
        self.lower = lower
        self.trend = trend
        return trend, trend == 1 and prior_trend == -1, trend == -1 and prior_trend == 1

    def reset(self) -> None:
        self.atr.reset()
        self.upper = None
        self.lower = None
        self.previous_close = None
        self.trend = 1


class SupertrendDualDirectionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    use_wilder_atr: bool = True
    warmup_days: PositiveInt = 36
    stop_loss_pct: PositiveFloat = 15.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SupertrendDualDirection(Strategy):
    """Reverse between long and short after delayed Supertrend transitions.

    FMZ 428703 uses three-day bars, ``hl2`` bands, ATR(10), multiplier 3,
    and submits each entry from the preceding bar's direction-change signal.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the account-balance ``notional_fraction``). A
    signal against an open position closes it reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending.
    ``on_stop`` cancels orders and closes reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, exit latch and shutdown close.
    """

    def __init__(self, config: SupertrendDualDirectionConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend = _DualDirectionSupertrend(
            int(config.atr_period),
            float(config.atr_multiplier),
            bool(config.use_wilder_atr),
        )
        self._previous_buy_signal = False
        self._previous_sell_signal = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal = signals
        close = bar.close.as_double()
        closing = False
        if sell_signal and is_long:
            closing, is_long = True, False
        if buy_signal and is_short:
            closing, is_short = True, False
        side = None
        if buy_signal and not is_long:
            side = OrderSide.BUY
        elif sell_signal and not is_short:
            side = OrderSide.SELL
        if closing:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        result = self._supertrend.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if result is None:
            return None
        execution_signals = (
            self._previous_buy_signal,
            self._previous_sell_signal,
        )
        _, self._previous_buy_signal, self._previous_sell_signal = result
        return execution_signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend.reset()
        self._previous_buy_signal = False
        self._previous_sell_signal = False
