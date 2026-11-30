from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-ema-crossover-trend-tracking"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def entry_direction(
    *,
    position: str,
    enable_long: bool,
    enable_short: bool,
    previous_close: float,
    close: float,
    previous_ema: float,
    ema: float,
    previous_macd: float,
    macd: float,
    previous_signal: float,
    signal: float,
) -> str | None:
    """Return the FMZ entry direction while preserving its flat-only lifecycle."""
    if position != "FLAT":
        return None
    long_signal = (
        enable_long
        and close > ema
        and previous_close > previous_ema
        and macd < 0.0
        and crossover(previous_macd, previous_signal, macd, signal)
    )
    if long_signal:
        return "LONG"
    short_signal = (
        enable_short
        and close < ema
        and previous_close < previous_ema
        and macd > 0.0
        and crossunder(previous_macd, previous_signal, macd, signal)
    )
    return "SHORT" if short_signal else None


def exit_levels(entry_price: float, stop_price: float, profit_factor: float, side: str) -> tuple[float, float]:
    """Return the fixed stop and target pair captured for a new position."""
    if side == "LONG":
        target = entry_price + (entry_price - stop_price) * profit_factor
    else:
        target = entry_price - (stop_price - entry_price) * profit_factor
    return stop_price, target


class _MovingAverage:
    """Reproduce a selectable PineScript SMA or EMA."""

    def __init__(self, period: int, *, simple: bool) -> None:
        self.period = period
        self.simple = simple
        self.values: deque[float] = deque(maxlen=period)
        self.ema = ExponentialMovingAverage(period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period if self.simple else self.ema.initialized

    @property
    def value(self) -> float:
        if self.simple:
            return sum(self.values) / len(self.values)
        return self.ema.value

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        if not self.simple:
            self.ema.update_raw(value)

    def reset(self) -> None:
        self.values.clear()
        self.ema.reset()


class _Macd:
    """Reproduce the FMZ MACD with independently selectable average types."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        *,
        simple_source: bool,
        simple_signal: bool,
    ) -> None:
        self.fast = _MovingAverage(fast_period, simple=simple_source)
        self.slow = _MovingAverage(slow_period, simple=simple_source)
        self.signal = _MovingAverage(signal_period, simple=simple_signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdEmaCrossoverTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the mixed-timeframe MACD and EMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_minutes: PositiveInt = 60
    ema_length: PositiveInt = 206
    fast_length: PositiveInt = 15
    slow_length: PositiveInt = 24
    signal_smoothing: PositiveInt = 9
    simple_oscillator: bool = True
    simple_signal: bool = True
    enable_long: bool = True
    enable_short: bool = True
    profit_factor_long: PositiveFloat = 1.9
    lowest_low_lookback: PositiveInt = 46
    profit_factor_short: PositiveFloat = 2.1
    highest_high_lookback: PositiveInt = 25
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MacdEmaCrossoverTrendTracking(Strategy):
    """Bar-based migration of FMZ strategy 442000.

    Managed runtime contract: entries (flat only, as in the source) go through the
    shared capital-fraction decision with the Runtime exposure snapshot; the source
    100%-of-equity sizing maps to order_fraction 1.0 at leverage 1, so new entries
    are rejected while current equity is below initial_capital. The source swing
    stop (lowest low / highest high at entry) and profit-factor target are kept;
    their exits cancel open orders and close reduce-only, latching until actually
    flat with no pending orders. A net position without recorded stop state for
    its side (restart or orphan) is closed through the same latch, since the swing
    stop cannot be rebuilt from the fill price alone.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    orphan-position close.
    """

    def __init__(self, config: MacdEmaCrossoverTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.lowest_low_lookback < 2 or config.highest_high_lookback < 2:
            raise ValueError("Stop lookback periods must be at least two")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.signal_minutes % 15 != 0:
            raise ValueError("Signal minutes must be divisible by the source interval")

        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.macd = _Macd(
            config.fast_length,
            config.slow_length,
            config.signal_smoothing,
            simple_source=config.simple_oscillator,
            simple_signal=config.simple_signal,
        )
        history_length = max(config.lowest_low_lookback, config.highest_high_lookback)
        self.lows: deque[float] = deque(maxlen=history_length)
        self.highs: deque[float] = deque(maxlen=history_length)
        self.bucket_id: int | None = None
        self.bucket_close = 0.0
        self.bucket_low = 0.0
        self.bucket_high = 0.0
        self.bucket_ema = 0.0
        self.bucket_trade = False
        self.previous_close: float | None = None
        self.previous_ema: float | None = None
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.active_stop: float | None = None
        self.active_target: float | None = None
        self.entry_submitted = False
        self.levels_side: str | None = None
        self._exit_pending = False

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
            self._process_source_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_source_bar(bar, trade=True)

    def _process_source_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        if trade:
            self._risk_step(low, high)
        self.ema.update_raw(close)
        bucket_ns = self.config.signal_minutes * 60 * 1_000_000_000
        current_bucket = bar.ts_event // bucket_ns

        if self.bucket_id is None:
            self._start_bucket(current_bucket, close, low, high, trade)
            return
        if current_bucket == self.bucket_id:
            self.bucket_close = close
            self.bucket_low = min(self.bucket_low, low)
            self.bucket_high = max(self.bucket_high, high)
            self.bucket_ema = self.ema.value
            self.bucket_trade = self.bucket_trade or trade
            return

        self._process_signal_bar(trade=self.bucket_trade)
        self._start_bucket(current_bucket, close, low, high, trade)

    def _start_bucket(self, bucket_id: int, close: float, low: float, high: float, trade: bool) -> None:
        self.bucket_id = bucket_id
        self.bucket_close = close
        self.bucket_low = low
        self.bucket_high = high
        self.bucket_ema = self.ema.value
        self.bucket_trade = trade

    def _process_signal_bar(self, *, trade: bool) -> None:
        close = self.bucket_close
        ema = self.bucket_ema
        self.lows.append(self.bucket_low)
        self.highs.append(self.bucket_high)
        self.macd.update_raw(close)
        if not self.ema.initialized or not self.macd.initialized:
            return

        macd = self.macd.line
        signal = self.macd.signal.value
        previous = (
            self.previous_close,
            self.previous_ema,
            self.previous_macd,
            self.previous_signal,
        )
        self.previous_close = close
        self.previous_ema = ema
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or any(value is None for value in previous):
            return
        if self._exit_pending or self._has_pending_orders():
            return

        position = self._position()
        if position != "FLAT":
            self._risk_step(self.bucket_low, self.bucket_high)
            return
        if self.entry_submitted:
            self._clear_levels()

        direction = entry_direction(
            position=position,
            enable_long=self.config.enable_long,
            enable_short=self.config.enable_short,
            previous_close=previous[0],  # type: ignore[arg-type]
            close=close,
            previous_ema=previous[1],  # type: ignore[arg-type]
            ema=ema,
            previous_macd=previous[2],  # type: ignore[arg-type]
            macd=macd,
            previous_signal=previous[3],  # type: ignore[arg-type]
            signal=signal,
        )
        if direction == "LONG" and len(self.lows) >= self.config.lowest_low_lookback:
            stop = min(tuple(self.lows)[-self.config.lowest_low_lookback :])
            if self._enter(OrderSide.BUY, close):
                self.active_stop, self.active_target = exit_levels(
                    close,
                    stop,
                    self.config.profit_factor_long,
                    direction,
                )
                self.levels_side = direction
        elif direction == "SHORT" and len(self.highs) >= self.config.highest_high_lookback:
            stop = max(tuple(self.highs)[-self.config.highest_high_lookback :])
            if self._enter(OrderSide.SELL, close):
                self.active_stop, self.active_target = exit_levels(
                    close,
                    stop,
                    self.config.profit_factor_short,
                    direction,
                )
                self.levels_side = direction

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _risk_step(self, low: float, high: float) -> None:
        """Run the stop/target exit, the exit latch and the orphan-position close."""
        position = self._position()
        if self._exit_pending:
            self._latch_exit(position != "FLAT")
            return
        if position == "FLAT" or self._has_pending_orders():
            return
        self._synchronize_target_with_fill(position)
        if (
            self.active_stop is None
            or self.active_target is None
            or self.levels_side != position
        ):
            # Net position without recorded stop state for its side (restart/orphan):
            # the swing stop cannot be rebuilt, so close instead of holding it unprotected.
            self._clear_levels()
            self._latch_exit(True)
            return
        if self._exit_if_triggered(position, low, high):
            self._clear_levels()
            self._latch_exit(True)

    def _exit_if_triggered(self, position: str, low: float, high: float) -> bool:
        assert self.active_stop is not None and self.active_target is not None
        if position == "LONG":
            return low <= self.active_stop or high >= self.active_target
        return high >= self.active_stop or low <= self.active_target

    def _clear_levels(self) -> None:
        self.active_stop = None
        self.active_target = None
        self.levels_side = None
        self.entry_submitted = False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _synchronize_target_with_fill(self, position: str) -> None:
        """Replace the signal-close target with the actual average fill price."""
        if not self.entry_submitted or self.active_stop is None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        profit_factor = (
            self.config.profit_factor_long
            if position == "LONG"
            else self.config.profit_factor_short
        )
        self.active_stop, self.active_target = exit_levels(
            positions[0].avg_px_open,
            self.active_stop,
            profit_factor,
            position,
        )
        self.entry_submitted = False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, close: float) -> bool:
        quantity = self._qty(close)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self.entry_submitted = True
        return True

    def _qty(self, price: float):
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.macd.reset()
        self.lows.clear()
        self.highs.clear()
        self.bucket_id = None
        self.previous_close = None
        self.previous_ema = None
        self.previous_macd = None
        self.previous_signal = None
        self.active_stop = None
        self.active_target = None
        self.entry_submitted = False
        self.levels_side = None
        self._exit_pending = False
