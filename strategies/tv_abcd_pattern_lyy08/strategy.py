from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot

STRATEGY_SLUG = "tv-abcd-pattern-lyy08"


def detect_fractals(
    highs: tuple[float, float, float, float, float],
    lows: tuple[float, float, float, float, float],
    *,
    regular: bool,
) -> tuple[bool, bool]:
    """Return top and bottom confirmations for the centered five-bar pivot."""
    if regular:
        top = highs[0] < highs[1] < highs[2] and highs[2] > highs[3] > highs[4]
        bottom = lows[0] > lows[1] > lows[2] and lows[2] < lows[3] < lows[4]
    else:
        top = highs[0] < highs[2] and highs[1] <= highs[2] >= highs[3] and highs[2] > highs[4]
        bottom = lows[0] > lows[2] and lows[1] >= lows[2] <= lows[3] and lows[2] < lows[4]
    return top, bottom


def abcd_direction(pivots: tuple[float, float, float, float, float]) -> str | None:
    """Return the source ABCD direction for five alternating pivot values."""
    _x, a, b, c, d = pivots
    ab = abs(a - b)
    bc = abs(b - c)
    if ab == 0.0 or bc == 0.0:
        return None
    abc = bc / ab
    bcd = abs(c - d) / bc
    if not (0.382 <= abc <= 0.886 and 1.13 <= bcd <= 2.618):
        return None
    if d < c:
        return "LONG"
    if d > c:
        return "SHORT"
    return None


class AbcdDetector:
    """Confirm five-bar fractals and emit only new ABCD pattern edges."""

    def __init__(self, *, regular_fractals: bool) -> None:
        self.regular_fractals = regular_fractals
        self.highs: deque[float] = deque(maxlen=5)
        self.lows: deque[float] = deque(maxlen=5)
        self.pivots: deque[float] = deque(maxlen=5)
        self.bar_index = -1
        self.last_top_index: int | None = None
        self.last_bottom_index: int | None = None
        self.previous_direction: str | None = None

    def update(self, high: float, low: float) -> str | None:
        """Consume one completed bar and return a fresh long or short signal."""
        self.bar_index += 1
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < 5:
            return None

        top, bottom = detect_fractals(
            tuple(self.highs),  # type: ignore[arg-type]
            tuple(self.lows),  # type: ignore[arg-type]
            regular=self.regular_fractals,
        )
        prior_top = self.last_top_index
        prior_bottom = self.last_bottom_index
        if top:
            self.last_top_index = self.bar_index
        if bottom:
            self.last_bottom_index = self.bar_index

        pivot: float | None = None
        if top and prior_bottom is not None and (prior_top is None or prior_top < prior_bottom):
            pivot = self.highs[2]
        elif bottom and prior_top is not None and (prior_bottom is None or prior_bottom < prior_top):
            pivot = self.lows[2]
        if pivot is not None:
            self.pivots.append(pivot)

        direction = abcd_direction(tuple(self.pivots)) if len(self.pivots) == 5 else None  # type: ignore[arg-type]
        signal = direction if direction is not None and direction != self.previous_direction else None
        self.previous_direction = direction
        return signal

    def reset(self) -> None:
        """Clear all rolling pattern state."""
        self.highs.clear()
        self.lows.clear()
        self.pivots.clear()
        self.bar_index = -1
        self.last_top_index = None
        self.last_bottom_index = None
        self.previous_direction = None


@dataclass
class TrailingState:
    """Mutable state for the source strategy's bar-to-bar trailing formulas."""

    direction: str | None = None
    entry_price: float = 0.0
    stop_triggered: bool = False
    profit_triggered: bool = False
    previous_stop: float | None = None
    stop_before_previous: float | None = None
    previous_profit: float | None = None
    profit_before_previous: float | None = None
    previous_high: float | None = None
    previous_low: float | None = None

    def start_trend(self, direction: str, entry_price: float) -> None:
        """Start a new signal trend and reset all source trigger variables."""
        self.direction = direction
        self.entry_price = entry_price
        self.stop_triggered = False
        self.profit_triggered = False
        self.previous_stop = None
        self.stop_before_previous = None
        self.previous_profit = None
        self.profit_before_previous = None
        self.previous_high = None
        self.previous_low = None


def update_trailing_exit(
    state: TrailingState,
    *,
    high: float,
    low: float,
    use_stop_loss: bool,
    stop_trail_pct: float,
    use_stop_trigger: bool,
    stop_trigger_pct: float,
    use_take_profit: bool,
    profit_trail_pct: float,
    use_take_profit_trigger: bool,
    take_profit_trigger_pct: float,
) -> bool:
    """Update the source trailing series and report an exit crossing.

    The take-profit formula intentionally places its trail beyond the current
    bar. This preserves the source behavior, where only a later bar gap can
    cross the previous value after the profit trigger has activated.
    """
    if state.direction not in {"LONG", "SHORT"} or state.entry_price <= 0.0:
        return False

    is_long = state.direction == "LONG"
    stop_ratio = stop_trail_pct / 100.0
    profit_ratio = profit_trail_pct / 100.0
    if use_stop_loss and use_stop_trigger:
        trigger = state.entry_price * (1.0 + stop_trigger_pct / 100.0) if is_long else state.entry_price * (1.0 - stop_trigger_pct / 100.0)
        state.stop_triggered = state.stop_triggered or (high >= trigger if is_long else low <= trigger)
    if use_take_profit and use_take_profit_trigger:
        trigger = state.entry_price * (1.0 + take_profit_trigger_pct / 100.0) if is_long else state.entry_price * (1.0 - take_profit_trigger_pct / 100.0)
        state.profit_triggered = state.profit_triggered or (high >= trigger if is_long else low <= trigger)

    if is_long:
        stop_value = low * (1.0 - stop_ratio)
        current_stop = max(stop_value, state.previous_stop or 0.0)
        profit_value = high * (1.0 + profit_ratio)
        current_profit = max(profit_value, state.previous_profit or 0.0)
        stop_cross = (
            state.previous_stop is not None
            and low < state.previous_stop
            and (
                state.previous_low is None
                or state.stop_before_previous is None
                or state.previous_low >= state.stop_before_previous
            )
        )
        profit_cross = (
            state.previous_profit is not None
            and high > state.previous_profit
            and (
                state.previous_high is None
                or state.profit_before_previous is None
                or state.previous_high <= state.profit_before_previous
            )
        )
    else:
        stop_value = high * (1.0 + stop_ratio)
        current_stop = min(stop_value, state.previous_stop or 999999.0)
        profit_value = low * (1.0 - profit_ratio)
        current_profit = min(profit_value, state.previous_profit or 999999.0)
        stop_cross = (
            state.previous_stop is not None
            and high > state.previous_stop
            and (
                state.previous_high is None
                or state.stop_before_previous is None
                or state.previous_high <= state.stop_before_previous
            )
        )
        profit_cross = (
            state.previous_profit is not None
            and low < state.previous_profit
            and (
                state.previous_low is None
                or state.profit_before_previous is None
                or state.previous_low >= state.profit_before_previous
            )
        )

    stop_active = use_stop_loss and (state.stop_triggered or not use_stop_trigger)
    profit_active = use_take_profit and (state.profit_triggered or not use_take_profit_trigger)
    should_exit = (stop_active and stop_cross) or (profit_active and profit_cross)
    state.stop_before_previous = state.previous_stop
    state.previous_stop = current_stop
    state.profit_before_previous = state.previous_profit
    state.previous_profit = current_profit
    state.previous_high = high
    state.previous_low = low
    return should_exit


class TvAbcdPatternLyy08Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """ABCD fractal pattern strategy configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    filter_bw: bool = False
    use_stop_loss: bool = True
    stop_trail_pct: float = 3.0
    use_stop_trigger: bool = True
    stop_trigger_pct: float = 2.0
    use_take_profit: bool = True
    profit_trail_pct: float = 1.0
    use_take_profit_trigger: bool = True
    take_profit_trigger_pct: float = 3.0
    max_total_exposure_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class TvAbcdPatternLyy08(Strategy):
    """Trade confirmed ABCD fractal patterns with the source trailing exits."""

    def __init__(self, config: TvAbcdPatternLyy08Config) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.detector = AbcdDetector(regular_fractals=config.filter_bw)
        self.trailing = TrailingState()
        self._pending_reversal: OrderSide | None = None

    def _validate_config(self) -> None:
        percentages = (
            self.config.stop_trail_pct,
            self.config.stop_trigger_pct,
            self.config.profit_trail_pct,
            self.config.take_profit_trigger_pct,
        )
        if any(value < 0.0 for value in percentages):
            raise ValueError("Trailing and trigger percentages must be non-negative")
        if self.config.order_fraction > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")
        if timedelta(days=self.config.warmup_days) < self.config.bar_type.spec.timedelta * 5:
            raise ValueError("warmup_days must cover the five-bar fractal window")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal, should_exit = self._update_signal_state(bar)
        if self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if should_exit and (is_long or is_short):
            self._pending_reversal = None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._pending_reversal is not None and not is_long and not is_short:
            side = self._pending_reversal
            self._pending_reversal = None
            self._enter(side, close)
            return

        if signal == "LONG":
            if is_short:
                self._pending_reversal = OrderSide.BUY
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif signal == "SHORT":
            if is_long:
                self._pending_reversal = OrderSide.SELL
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _update_signal_state(self, bar: Bar) -> tuple[str | None, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        signal = self.detector.update(high, low)
        if signal is not None:
            if signal != self.trailing.direction:
                self.trailing.start_trend(signal, bar.close.as_double())
            else:
                # A same-side pattern refreshes valuewhen(isLong/isShort, close)
                # without resetting the Pine trailing series or trigger flags.
                self.trailing.entry_price = bar.close.as_double()
        should_exit = update_trailing_exit(
            self.trailing,
            high=high,
            low=low,
            use_stop_loss=self.config.use_stop_loss,
            stop_trail_pct=self.config.stop_trail_pct,
            use_stop_trigger=self.config.use_stop_trigger,
            stop_trigger_pct=self.config.stop_trigger_pct,
            use_take_profit=self.config.use_take_profit,
            profit_trail_pct=self.config.profit_trail_pct,
            use_take_profit_trigger=self.config.use_take_profit_trigger,
            take_profit_trigger_pct=self.config.take_profit_trigger_pct,
        )
        return signal, should_exit

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="best-abcd-pattern-trailing",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="best-abcd-pattern-trailing",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self.detector.reset()
        self.trailing = TrailingState()
        self._pending_reversal = None
