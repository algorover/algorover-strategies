from __future__ import annotations

from collections import deque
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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-double-optimization"


MovingAverageMethod = Literal["EMA", "SMA"]
PriceSource = Literal["close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"]
PositionSide = Literal["LONG", "SHORT"]


def crosses_over(previous: float | None, current: float | None, level: float) -> bool:
    """Return whether a Pine-compatible crossover occurred at the current bar."""
    return previous is not None and current is not None and previous <= level < current


def crosses_under(previous: float | None, current: float | None, level: float) -> bool:
    """Return whether a Pine-compatible crossunder occurred at the current bar."""
    return previous is not None and current is not None and previous >= level > current


def delayed_event(events: deque[bool], delay: int) -> bool:
    """Return a historical boolean event using Pine's series indexing semantics."""
    if delay < 0:
        raise ValueError("Cross delays cannot be negative")
    if len(events) <= delay:
        return False
    return events[-delay - 1]


def select_bar_price(bar: Bar, source: PriceSource) -> float:
    """Return the configured OHLC-derived source value for one bar."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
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
        return (high + low + close + close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    return close


def protective_exit_reason(
    side: PositionSide,
    high: float,
    low: float,
    average_price: float,
    *,
    use_stop_loss: bool,
    stop_loss_pct: float,
    use_take_profit: bool,
    take_profit_pct: float,
) -> Literal["STOP_LOSS", "TAKE_PROFIT"] | None:
    """Return the first configured protective level touched by a completed bar."""
    if side == "LONG":
        stop_price = average_price * (1.0 - stop_loss_pct / 100.0)
        take_price = average_price * (1.0 + take_profit_pct / 100.0)
        if use_stop_loss and low <= stop_price:
            return "STOP_LOSS"
        if use_take_profit and high >= take_price:
            return "TAKE_PROFIT"
        return None

    stop_price = average_price * (1.0 + stop_loss_pct / 100.0)
    take_price = average_price * (1.0 - take_profit_pct / 100.0)
    if use_stop_loss and high >= stop_price:
        return "STOP_LOSS"
    if use_take_profit and low <= take_price:
        return "TAKE_PROFIT"
    return None


class _SeededEma:
    """Calculate an EMA seeded by its first sample, matching the source behavior."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _MovingAverage:
    """Calculate one of the two moving-average methods exposed by the source."""

    def __init__(self, period: int, method: MovingAverageMethod) -> None:
        self.period = period
        self.method = method
        self.samples: deque[float] = deque(maxlen=period)
        self.ema = _SeededEma(period)

    def update(self, value: float) -> float | None:
        if self.method == "EMA":
            return self.ema.update(value)
        self.samples.append(value)
        if len(self.samples) < self.period:
            return None
        return sum(self.samples) / self.period

    def reset(self) -> None:
        self.samples.clear()
        self.ema.reset()


class _MacdPointCross:
    """Calculate MACD and signal values needed for zero-point crossing rules."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        oscillator_method: MovingAverageMethod,
        signal_method: MovingAverageMethod,
    ) -> None:
        self.fast = _MovingAverage(fast_period, oscillator_method)
        self.slow = _MovingAverage(slow_period, oscillator_method)
        self.signal_average = _MovingAverage(signal_period, signal_method)
        self.previous_macd: float | None = None
        self.macd: float | None = None
        self.previous_signal: float | None = None
        self.signal: float | None = None

    def update(self, value: float) -> None:
        fast = self.fast.update(value)
        slow = self.slow.update(value)
        if fast is None or slow is None:
            return
        current_macd = fast - slow
        current_signal = self.signal_average.update(current_macd)
        if current_signal is None:
            return
        self.previous_macd = self.macd
        self.previous_signal = self.signal
        self.macd = current_macd
        self.signal = current_signal

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal_average.reset()
        self.previous_macd = None
        self.macd = None
        self.previous_signal = None
        self.signal = None


class _DirectionalSignal:
    """Track one directional MACD rule and return its entry and reverse events."""

    def __init__(
        self,
        *,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        oscillator_method: MovingAverageMethod,
        signal_method: MovingAverageMethod,
        cross_point: float,
        macd_delay: int,
        signal_must_cross: bool,
        signal_delay: int,
        bullish: bool,
    ) -> None:
        self.indicator = _MacdPointCross(
            fast_period,
            slow_period,
            signal_period,
            oscillator_method,
            signal_method,
        )
        self.cross_point = cross_point
        self.macd_delay = macd_delay
        self.signal_must_cross = signal_must_cross
        self.signal_delay = signal_delay
        self.bullish = bullish
        history_size = max(macd_delay, signal_delay) + 1
        self.entry_macd_events: deque[bool] = deque(maxlen=history_size)
        self.entry_signal_events: deque[bool] = deque(maxlen=history_size)
        self.detected_entry_side = False

    def update(self, value: float) -> tuple[bool, bool] | None:
        """Return `(entry, reverse)` after updating one directional rule."""
        self.indicator.update(value)
        indicator = self.indicator
        if indicator.previous_macd is None or indicator.macd is None:
            return None
        if indicator.previous_signal is None or indicator.signal is None:
            return None

        macd_over = crosses_over(indicator.previous_macd, indicator.macd, self.cross_point)
        macd_under = crosses_under(indicator.previous_macd, indicator.macd, self.cross_point)
        signal_over = crosses_over(indicator.previous_signal, indicator.signal, self.cross_point)
        signal_under = crosses_under(indicator.previous_signal, indicator.signal, self.cross_point)
        entry_macd = macd_over if self.bullish else macd_under
        reverse_macd = macd_under if self.bullish else macd_over
        entry_signal = signal_over if self.bullish else signal_under
        reverse_signal = signal_under if self.bullish else signal_over

        if entry_macd:
            self.detected_entry_side = True
        elif reverse_macd:
            self.detected_entry_side = False
        self.entry_macd_events.append(entry_macd)
        self.entry_signal_events.append(entry_signal)

        if self.signal_must_cross:
            entry = self.detected_entry_side and delayed_event(
                self.entry_signal_events,
                self.signal_delay,
            )
            reverse = not self.detected_entry_side and reverse_signal
        else:
            entry = delayed_event(self.entry_macd_events, self.macd_delay)
            reverse = reverse_macd
        return entry, reverse

    def reset(self) -> None:
        self.indicator.reset()
        self.entry_macd_events.clear()
        self.entry_signal_events.clear()
        self.detected_entry_side = False


class MacdDoubleOptimizationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving representable defaults from FMZ strategy 439613."""

    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    fast_length_long: PositiveInt = 13
    slow_length_long: PositiveInt = 19
    source_long: PriceSource = "close"
    signal_length_long: PositiveInt = 9
    oscillator_ma_long: MovingAverageMethod = "EMA"
    signal_ma_long: MovingAverageMethod = "EMA"
    cross_point_long: float = 0.0
    macd_cross_delay_long: int = 0
    signal_must_cross_long: bool = False
    signal_cross_delay_long: int = 0
    allow_short: bool = True
    fast_length_short: PositiveInt = 11
    slow_length_short: PositiveInt = 20
    source_short: PriceSource = "close"
    signal_length_short: PositiveInt = 9
    oscillator_ma_short: MovingAverageMethod = "EMA"
    signal_ma_short: MovingAverageMethod = "EMA"
    cross_point_short: float = 0.0
    macd_cross_delay_short: int = 1
    signal_must_cross_short: bool = False
    signal_cross_delay_short: int = 0
    use_stop_loss_long: bool = False
    stop_loss_long_pct: float = 1.0
    use_take_profit_long: bool = False
    take_profit_long_pct: float = 1.0
    use_stop_loss_short: bool = True
    stop_loss_short_pct: float = 21.0
    use_take_profit_short: bool = True
    take_profit_short_pct: float = 20.0
    stop_loss_pct: PositiveFloat = 21.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class MacdDoubleOptimization(Strategy):
    """Run the dual-direction MACD point-cross strategy from FMZ 439613.

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal
    closes the open position reduce-only first and defers the new entry until
    on_position_closed proves the account flat with no pending orders (no
    single position-plus-quantity reversal order). The source's optional
    per-side stop/take-profit levels are kept; the added mandatory
    stop_loss_pct (not in the source) is checked for both sides from the
    actual average entry price. Every protective exit, and a net position
    without a strategy position record, cancels open orders and closes
    reduce-only, latching until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, mandatory stop_loss_pct and exit latch.
    """

    def __init__(self, config: MacdDoubleOptimizationConfig) -> None:
        super().__init__(config)
        if config.fast_length_long >= config.slow_length_long:
            raise ValueError("The long fast length must be less than the slow length")
        if config.fast_length_short >= config.slow_length_short:
            raise ValueError("The short fast length must be less than the slow length")
        if config.macd_cross_delay_long < 0 or config.signal_cross_delay_long < 0:
            raise ValueError("Long cross delays cannot be negative")
        if config.macd_cross_delay_short < 0 or config.signal_cross_delay_short < 0:
            raise ValueError("Short cross delays cannot be negative")
        percentages = (
            config.stop_loss_long_pct,
            config.take_profit_long_pct,
            config.stop_loss_short_pct,
            config.take_profit_short_pct,
        )
        if any(value < 0.0 for value in percentages):
            raise ValueError("Protective percentages cannot be negative")
        for name in ("stop_loss_long_pct", "stop_loss_short_pct", "stop_loss_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

        self.instrument: Instrument | None = None
        self.long_signal = _DirectionalSignal(
            fast_period=int(config.fast_length_long),
            slow_period=int(config.slow_length_long),
            signal_period=int(config.signal_length_long),
            oscillator_method=config.oscillator_ma_long,
            signal_method=config.signal_ma_long,
            cross_point=float(config.cross_point_long),
            macd_delay=int(config.macd_cross_delay_long),
            signal_must_cross=config.signal_must_cross_long,
            signal_delay=int(config.signal_cross_delay_long),
            bullish=True,
        )
        self.short_signal = _DirectionalSignal(
            fast_period=int(config.fast_length_short),
            slow_period=int(config.slow_length_short),
            signal_period=int(config.signal_length_short),
            oscillator_method=config.oscillator_ma_short,
            signal_method=config.signal_ma_short,
            cross_point=float(config.cross_point_short),
            macd_delay=int(config.macd_cross_delay_short),
            signal_must_cross=config.signal_must_cross_short,
            signal_delay=int(config.signal_cross_delay_short),
            bullish=False,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signals = self._update_signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        position = self._open_position()
        side = self._position_side(position)
        exit_now = in_position and (
            self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
            or side is None
            or self._protective_exit(bar, position, side)
        )
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            in_position = False
            position = None
            side = None
        if signals is None or self._has_pending_orders():
            return

        close = bar.close.as_double()
        long_entry, long_reverse, short_entry, short_reverse = signals
        if side == "LONG":
            if self.config.allow_short and short_entry:
                self._reverse(OrderSide.SELL, close)
            elif self.config.allow_long and not self.config.allow_short and long_reverse:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side == "SHORT":
            if self.config.allow_long and long_entry:
                self._reverse(OrderSide.BUY, close)
            elif self.config.allow_short and not self.config.allow_long and short_reverse:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.config.allow_long and long_entry:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and short_entry:
            self._enter(OrderSide.SELL, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        order_side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(order_side, price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Mandatory percent stop from the actual average fill; a missing record fails closed."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_signals(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        """Return `(long_entry, long_reverse, short_entry, short_reverse)`."""
        long_result = self.long_signal.update(select_bar_price(bar, self.config.source_long))
        short_result = self.short_signal.update(select_bar_price(bar, self.config.source_short))
        if long_result is None or short_result is None:
            return None
        return long_result[0], long_result[1], short_result[0], short_result[1]

    def _protective_exit(self, bar: Bar, position, side: PositionSide) -> bool:
        """Return whether the current position touched an enabled protective level."""
        if side == "LONG":
            use_stop = self.config.use_stop_loss_long
            stop_pct = float(self.config.stop_loss_long_pct)
            use_take = self.config.use_take_profit_long
            take_pct = float(self.config.take_profit_long_pct)
        else:
            use_stop = self.config.use_stop_loss_short
            stop_pct = float(self.config.stop_loss_short_pct)
            use_take = self.config.use_take_profit_short
            take_pct = float(self.config.take_profit_short_pct)
        return protective_exit_reason(
            side,
            bar.high.as_double(),
            bar.low.as_double(),
            float(position.avg_px_open),
            use_stop_loss=use_stop,
            stop_loss_pct=stop_pct,
            use_take_profit=use_take,
            take_profit_pct=take_pct,
        ) is not None

    def _open_position(self):
        """Return the current strategy position, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    @staticmethod
    def _position_side(position) -> PositionSide | None:
        """Return the direction of an open Nautilus position."""
        if position is None:
            return None
        if position.is_long:
            return "LONG"
        if position.is_short:
            return "SHORT"
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reverse(self, order_side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (order_side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter(self, order_side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.long_signal.reset()
        self.short_signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
