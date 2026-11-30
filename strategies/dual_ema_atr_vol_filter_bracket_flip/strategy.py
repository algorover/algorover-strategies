from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "dual-ema-atr-vol-filter-bracket-flip"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class DualEmaAtrVolFilterBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 10
    ema_slow_length: PositiveInt = 30
    atr_length: PositiveInt = 14
    atr_mean_length: PositiveInt = 20
    atr_std_length: PositiveInt = 20
    stop_atr_mult: PositiveFloat = 2.0
    take_profit_atr_mult: PositiveFloat = 4.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class DualEmaAtrVolFilterBracketFlip(Strategy):
    """Dual EMA crossover gated by high ATR regime with ATR brackets.

    FMZ index 4818 (Volatility-Filtered-Dual-EMA-Crossover-High-Sharpe-Ratio-Strategy.md).
    Long on ``crossover(ema_fast, ema_slow)`` when ``atr > sma(atr)+stdev(atr)``; mirror
    for shorts. Pine ``strategy.exit`` stop/limit recalculated from prior bar close each bar
    (2x and 4x ATR), checked against current bar low/high. Source 1m bars.
    Review 2026-08-20: bracket exits use prior-bar ATR anchors with current-bar low/high
    touch.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing balance-based ``notional_fraction``). An opposite
    crossover closes reduce-only first and defers the new entry to ``on_position_closed``,
    which opens only when flat with no pending orders. A bracket stop/target touch (or a
    net position without a strategy position record) latches: cancel open orders and keep
    closing reduce-only until flat with nothing pending; no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip and
    bracket exit latch.
    """

    def __init__(self, config: DualEmaAtrVolFilterBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._atr = _WilderAtr(int(config.atr_length))
        self._atr_history: deque[float] = deque(maxlen=int(config.atr_mean_length))
        self._prev_close: float | None = None
        self._prev_atr: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        prev_close = self._prev_close
        prev_atr = self._prev_atr
        long_entry, short_entry = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if long_entry and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, in_position=is_short)
            return
        if short_entry and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, in_position=is_long)
            return

        if in_position and not self._has_strategy_position():
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(in_position)
            return
        if prev_close is None or prev_atr is None:
            return
        stop_mult = float(self.config.stop_atr_mult)
        tp_mult = float(self.config.take_profit_atr_mult)
        if is_long:
            stop = prev_close - stop_mult * prev_atr
            target = prev_close + tp_mult * prev_atr
            if low <= stop or high >= target:
                self._latch_exit(in_position)
        elif is_short:
            stop = prev_close + stop_mult * prev_atr
            target = prev_close - tp_mult * prev_atr
            if high >= stop or low <= target:
                self._latch_exit(in_position)

    def _flip_or_enter(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _has_strategy_position(self) -> bool:
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr_val = self._atr.update(high, low, close)
        self._prev_ema_fast = self._ema_fast
        self._prev_ema_slow = self._ema_slow
        self._ema_fast = _ema_next(self._ema_fast, close, int(self.config.ema_fast_length))
        self._ema_slow = _ema_next(self._ema_slow, close, int(self.config.ema_slow_length))
        long_entry = short_entry = False

        if atr_val is not None:
            self._atr_history.append(atr_val)
            if (
                self._prev_ema_fast is not None
                and self._prev_ema_slow is not None
                and self._ema_fast is not None
                and self._ema_slow is not None
                and len(self._atr_history) == self.config.atr_mean_length
            ):
                values = list(self._atr_history)
                mean = sum(values) / len(values)
                variance = sum((value - mean) ** 2 for value in values) / len(values)
                std = sqrt(variance)
                high_vol = atr_val > mean + std
                long_entry = (
                    high_vol
                    and _crossed_over(
                        self._prev_ema_fast,
                        self._prev_ema_slow,
                        self._ema_fast,
                        self._ema_slow,
                    )
                )
                short_entry = (
                    high_vol
                    and _crossed_under(
                        self._prev_ema_fast,
                        self._prev_ema_slow,
                        self._ema_fast,
                        self._ema_slow,
                    )
                )

        self._prev_close = close
        self._prev_atr = atr_val
        return (long_entry, short_entry) if trade else (False, False)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_fast = None
        self._ema_slow = None
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._atr_history.clear()
        self._prev_close = None
        self._prev_atr = None
