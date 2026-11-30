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


class _DoubleFractalSignals:
    """Replicate Pine fractals and ``valuewhen(..., occurrence=1)`` levels."""

    def __init__(self) -> None:
        self._highs: deque[float] = deque(maxlen=9)
        self._lows: deque[float] = deque(maxlen=9)
        self._up_occurrences: deque[float] = deque(maxlen=2)
        self._down_occurrences: deque[float] = deque(maxlen=2)
        self._previous_close: float | None = None
        self._previous_up_level: float | None = None
        self._previous_down_level: float | None = None

    @staticmethod
    def _is_up(values: list[float]) -> bool:
        candidate = values[-3]
        right_is_lower = values[-2] < candidate and values[-1] < candidate
        if not right_is_lower:
            return False
        for extension in range(0, 5):
            start = len(values) - (5 + extension)
            if start < 0:
                continue
            left = values[start : len(values) - 3]
            if left[0] < candidate and left[1] < candidate and all(
                value <= candidate for value in left[2:]
            ):
                return True
        return False

    @staticmethod
    def _is_down(values: list[float]) -> bool:
        candidate = values[-3]
        right_is_higher = values[-2] > candidate and values[-1] > candidate
        if not right_is_higher:
            return False
        for extension in range(0, 5):
            start = len(values) - (5 + extension)
            if start < 0:
                continue
            left = values[start : len(values) - 3]
            if left[0] > candidate and left[1] > candidate and all(
                value >= candidate for value in left[2:]
            ):
                return True
        return False

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Return ``(long_signal, short_signal)`` for the newly closed bar."""
        self._highs.append(high)
        self._lows.append(low)
        highs = list(self._highs)
        lows = list(self._lows)

        if len(highs) >= 5 and self._is_up(highs):
            self._up_occurrences.append(highs[-3])
        if len(lows) >= 5 and self._is_down(lows):
            self._down_occurrences.append(lows[-3])

        up_level = self._up_occurrences[0] if len(self._up_occurrences) == 2 else None
        down_level = self._down_occurrences[0] if len(self._down_occurrences) == 2 else None
        long_signal = bool(
            up_level is not None
            and self._previous_close is not None
            and self._previous_up_level is not None
            and close > up_level
            and self._previous_close <= self._previous_up_level
        )
        short_signal = bool(
            down_level is not None
            and self._previous_close is not None
            and self._previous_down_level is not None
            and close < down_level
            and self._previous_close >= self._previous_down_level
        )

        self._previous_close = close
        self._previous_up_level = up_level
        self._previous_down_level = down_level
        return long_signal, short_signal

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._up_occurrences.clear()
        self._down_occurrences.clear()
        self._previous_close = None
        self._previous_up_level = None
        self._previous_down_level = None


STRATEGY_SLUG = "double-fractal-breakout-strategy"


class DoubleFractalBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class DoubleFractalBreakoutStrategy(Strategy):
    """Trade close crossovers of the prior confirmed up/down fractal levels.

    FMZ strategy 440439 uses one-hour bars. Pine ``valuewhen`` occurrence one
    intentionally selects the fractal before the most recently confirmed one.
    Opposite signals close the current net position reduce-only first and open the
    other side only after ``on_position_closed`` proves the account flat with no
    pending orders.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (``order_fraction`` replaces the old balance-based
    ``notional_fraction``). The added ``stop_loss_pct`` loss exit closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DoubleFractalBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _DoubleFractalSignals()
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
        long_signal, short_signal = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._risk_guard(bar.high.as_double(), bar.low.as_double()):
            return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if long_signal and not is_long:
            self._open_when_flat(OrderSide.BUY, close)
        elif short_signal and not is_short:
            self._open_when_flat(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        """Update fractal state; signals are acted on only by ``on_bar``."""
        del trade
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _risk_guard(self, high: float, low: float) -> bool:
        """Apply the loss exit and exit latch; True while an exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open_when_flat(self, side: OrderSide, price: float) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, price)
            return
        self._deferred_entry = (side, price)
        if not self._has_pending():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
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
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
