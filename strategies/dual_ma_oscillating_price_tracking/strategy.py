from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-oscillating-price-tracking"


class EntryDirection(Enum):
    """Represent an entry emitted after all source conditions are satisfied."""

    LONG = "long"
    SHORT = "short"


@dataclass(frozen=True)
class SignalDecision:
    """Describe source actions produced by one completed bar."""

    close_long: bool = False
    close_short: bool = False
    entry: EntryDirection | None = None
    stop_triggered: bool = False


class _SmaSeededEma:
    """Calculate an EMA with the SMA seed used by Pine indicators."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class _Wma:
    """Calculate a rolling linearly weighted moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        denominator = self.period * (self.period + 1) / 2
        return sum((index + 1) * item for index, item in enumerate(self._values)) / denominator


class _HullMovingAverage:
    """Calculate the source Hull moving average without external indicator state."""

    def __init__(self, period: int) -> None:
        self._half = _Wma(max(1, period // 2))
        self._full = _Wma(period)
        self._final = _Wma(max(1, round(period**0.5)))

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._final.update(2.0 * half - full)


class _Rma:
    """Calculate Pine's running moving average with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class _Rsi:
    """Calculate RSI from Wilder averages of completed-bar close changes."""

    def __init__(self, period: int) -> None:
        self._gain = _Rma(period)
        self._loss = _Rma(period)
        self._previous: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous is None:
            self._previous = close
            return None
        change = close - self._previous
        self._previous = close
        average_gain = self._gain.update(max(change, 0.0))
        average_loss = self._loss.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class SourceSignalState:
    """Reproduce the default FMZ signal, buffer, stop, and RSI lifecycle."""

    def __init__(
        self,
        coloured_period: int,
        medium_period: int,
        supertrend_factor: float,
        supertrend_period: int,
        chaikin_length: int,
        chaikin_roc_length: int,
        chaikin_threshold: float,
        rsi_period: int,
        overbought: float,
        oversold: float,
        long_take_profit_rsi: float,
        short_take_profit_rsi: float,
        stop_fraction: float,
    ) -> None:
        self.hull = _HullMovingAverage(coloured_period)
        self.medium_ema = _SmaSeededEma(medium_period)
        self.range_ema = _SmaSeededEma(chaikin_length)
        self.range_history: deque[float] = deque(maxlen=chaikin_roc_length + 1)
        self.atr = _Rma(supertrend_period)
        self.rsi = _Rsi(rsi_period)
        self.supertrend_factor = supertrend_factor
        self.chaikin_threshold = chaikin_threshold
        self.overbought = overbought
        self.oversold = oversold
        self.long_take_profit_rsi = long_take_profit_rsi
        self.short_take_profit_rsi = short_take_profit_rsi
        self.stop_fraction = stop_fraction
        self.previous_close: float | None = None
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.supertrend_direction = 1
        self.hull_history: deque[float] = deque(maxlen=3)
        self.coloured_direction = 1
        self.stbuy = 0
        self.stsell = 0
        self.long_buffer = False
        self.short_buffer = False
        self.trigger_long = False
        self.trigger_short = False
        self.longe = False
        self.shorte = False
        self.up = False
        self.down = False
        self.entry_value_up = 0.0
        self.entry_value_down = 0.0
        self.stop_up = 0.0
        self.stop_down = 0.0
        self.stop_triggered = False
        self.saw_overbought = False
        self.saw_oversold = False

    def warmup(self, high: float, low: float, close: float) -> None:
        """Warm indicator state without creating pre-window trading state."""
        hull = self.hull.update(close)
        self.medium_ema.update(close)
        self._update_supertrend(high, low, close)
        self._update_chaikin(high - low)
        self.rsi.update(close)
        self._update_coloured_direction(hull)

    def update(self, open_price: float, high: float, low: float, close: float) -> SignalDecision:
        hull = self.hull.update(close)
        medium = self.medium_ema.update(close)
        supertrend = self._update_supertrend(high, low, close)
        chaikin = self._update_chaikin(high - low)
        rsi = self.rsi.update(close)
        self._update_coloured_direction(hull)

        if rsi is not None and rsi > self.overbought:
            self.saw_overbought = True
        if rsi is not None and rsi < self.oversold:
            self.saw_oversold = True
        if self.entry_value_up > 0.0 and low < self.stop_up:
            self.stop_triggered = True

        stop_hit = self.stop_triggered
        close_long = bool(
            (self.saw_overbought and rsi is not None and rsi < self.long_take_profit_rsi)
            or self.shorte
            or self.stop_triggered
        )
        close_short = bool(
            (self.saw_oversold and rsi is not None and rsi > self.short_take_profit_rsi)
            or self.longe
            or self.stop_triggered
        )
        if close_long:
            self.up = False
            self.longe = False
            self.saw_overbought = False
            self.stop_triggered = False
            self.entry_value_up = 0.0
            self.stop_up = 0.0
        if close_short:
            self.down = False
            self.shorte = False
            self.saw_oversold = False
            self.stop_triggered = False
            self.entry_value_down = 0.0
            self.stop_down = 0.0

        if medium is not None:
            if close < medium:
                self.trigger_long = False
                self.trigger_short = True
            elif close > medium:
                self.trigger_short = False
                self.trigger_long = True

        long_signal = False
        short_signal = False
        if hull is not None and supertrend is not None:
            self.stbuy = self.stbuy + 1 if self.coloured_direction == 1 and supertrend == 1 else 0
            self.stsell = self.stsell + 1 if self.coloured_direction == -1 and supertrend == -1 else 0
            long_signal = self.stbuy == 1
            short_signal = self.stsell == 1
        if long_signal:
            self.long_buffer = True
        if short_signal:
            self.short_buffer = True

        ready = medium is not None and chaikin is not None
        self.longe = bool(ready and self.long_buffer and self.trigger_long and chaikin > self.chaikin_threshold)
        self.shorte = bool(ready and self.short_buffer and self.trigger_short and chaikin > self.chaikin_threshold)
        entry: EntryDirection | None = None
        if self.longe and close > open_price:
            self.up = True
            self.down = False
            self.entry_value_up = close
            self.stop_up = close - self.stop_fraction * (high - low)
            self.stop_down = 0.0
            self.long_buffer = False
            entry = EntryDirection.LONG
        if self.shorte and close < open_price:
            self.down = True
            self.up = False
            self.entry_value_down = close
            self.stop_down = close + self.stop_fraction * (high - low)
            self.stop_up = 0.0
            self.short_buffer = False
            entry = EntryDirection.SHORT
        return SignalDecision(
            close_long=close_long, close_short=close_short, entry=entry, stop_triggered=stop_hit,
        )

    def _update_coloured_direction(self, hull: float | None) -> None:
        if hull is None:
            return
        previous = tuple(self.hull_history)
        if len(previous) >= 2 and hull > max(previous[-2:]):
            self.coloured_direction = 1
        elif len(previous) >= 2 and hull < min(previous[-2:]):
            self.coloured_direction = -1
        self.hull_history.append(hull)

    def _update_supertrend(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(true_range, abs(high - self.previous_close), abs(low - self.previous_close))
        atr = self.atr.update(true_range)
        if atr is None:
            self.previous_close = close
            return None
        up = (high + low) / 2.0 - self.supertrend_factor * atr
        down = (high + low) / 2.0 + self.supertrend_factor * atr
        previous_up = self.trend_up
        previous_down = self.trend_down
        if previous_up is not None and self.previous_close is not None and self.previous_close > previous_up:
            self.trend_up = max(up, previous_up)
        else:
            self.trend_up = up
        if previous_down is not None and self.previous_close is not None and self.previous_close < previous_down:
            self.trend_down = min(down, previous_down)
        else:
            self.trend_down = down
        if previous_down is not None and close > previous_down:
            self.supertrend_direction = 1
        elif previous_up is not None and close < previous_up:
            self.supertrend_direction = -1
        self.previous_close = close
        return self.supertrend_direction

    def _update_chaikin(self, candle_range: float) -> float | None:
        value = self.range_ema.update(candle_range)
        if value is None:
            return None
        self.range_history.append(value)
        if len(self.range_history) <= self.range_history.maxlen - 1:
            return None
        previous = self.range_history[0]
        if previous == 0.0:
            return None
        return 100.0 * (value - previous) / previous


def percent_stop_breached(*, side: int, average_entry: float, high: float, low: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the actual average fill.

    Compare scaled by 100 to avoid float boundary misses.
    """
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class DualMaOscillatingPriceTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the migrated default FMZ execution path.

    The legacy fixed ``quantity`` is replaced by managed capital-fraction sizing:
    ``initial_capital * leverage * order_fraction`` is the target opening notional,
    capped by Runtime current equity and existing exposure.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    coloured_period: PositiveInt = 18
    medium_period: PositiveInt = 55
    supertrend_factor: PositiveFloat = 3.618
    supertrend_period: PositiveInt = 5
    chaikin_length: PositiveInt = 10
    chaikin_roc_length: PositiveInt = 12
    chaikin_threshold: float = 3.5
    rsi_period: PositiveInt = 11
    overbought: PositiveFloat = 70.0
    oversold: PositiveFloat = 30.0
    long_take_profit_rsi: PositiveFloat = 63.8
    short_take_profit_rsi: PositiveFloat = 36.2
    stop_fraction: PositiveFloat = 0.7
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 8
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class DualMaOscillatingPriceTracking(Strategy):
    """Trade the default completed-bar behavior of FMZ strategy 441066."""

    def __init__(self, config: DualMaOscillatingPriceTrackingConfig) -> None:
        if not config.oversold < config.short_take_profit_rsi < config.long_take_profit_rsi < config.overbought:
            raise ValueError("RSI levels must be ordered from oversold through overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_state = SourceSignalState(
            coloured_period=config.coloured_period,
            medium_period=config.medium_period,
            supertrend_factor=config.supertrend_factor,
            supertrend_period=config.supertrend_period,
            chaikin_length=config.chaikin_length,
            chaikin_roc_length=config.chaikin_roc_length,
            chaikin_threshold=config.chaikin_threshold,
            rsi_period=config.rsi_period,
            overbought=config.overbought,
            oversold=config.oversold,
            long_take_profit_rsi=config.long_take_profit_rsi,
            short_take_profit_rsi=config.short_take_profit_rsi,
            stop_fraction=config.stop_fraction,
        )
        self._exit_pending = False
        self._pending_reversal: EntryDirection | None = None
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.signal_state.warmup(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        decision = self._update_state(bar)
        self._last_close = bar.close.as_double()
        side = self._current_side()
        if (
            self._exit_pending
            or (decision.stop_triggered and side == 1)
            or self._percent_stop_breached(bar, side)
        ):
            self._latch_risk_exit(side)
            return
        if not self._has_pending_orders():
            self._pending_reversal = None
        closed = False
        if decision.close_long and side == 1:
            self._close_position()
            side, closed = 0, True
        if decision.close_short and side == -1:
            self._close_position()
            side, closed = 0, True
        direction = decision.entry
        if direction is None:
            return
        target = 1 if direction is EntryDirection.LONG else -1
        if side == target:
            return
        if side != 0:
            self._close_position()
            closed = True
        if closed:
            # Close-then-open: the replacement opening is sized only after the
            # reduce-only close has left the account flat (see on_position_closed).
            self._pending_reversal = direction
            return
        self._pending_reversal = None
        self._submit_entry(direction, self._last_close)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _percent_stop_breached(self, bar: Bar, side: int) -> bool:
        if side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return percent_stop_breached(
            side=side,
            average_entry=average_entry,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_loss_pct=self.config.stop_loss_pct,
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def on_position_closed(self, event) -> None:
        """Open a pending reversal once the reduce-only close has flattened the account."""
        direction = self._pending_reversal
        if direction is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._submit_entry(direction, self._last_close)

    def _update_state(self, bar: Bar) -> SignalDecision:
        return self.signal_state.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _submit_entry(self, direction: EntryDirection, price: float | None) -> None:
        assert self.instrument is not None
        if price is None or self._has_pending_orders():
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction is EntryDirection.LONG else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._pending_reversal = None
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = None
        self._last_close = None
