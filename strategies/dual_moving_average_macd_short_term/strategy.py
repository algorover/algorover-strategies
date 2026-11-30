from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-macd-short-term"


def _crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    return previous_left <= previous_right and left > right


def _crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    return previous_left >= previous_right and left < right


def _cross(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    return _crossover(previous_left, previous_right, left, right) or _crossunder(
        previous_left,
        previous_right,
        left,
        right,
    )


def fmz_signal(
    *,
    proximity: bool,
    close: float,
    ema_fast: float,
    ema_slow: float,
    previous_k: float,
    k: float,
    histogram: float,
    oversold: float,
    overbought: float,
) -> str | None:
    """Return the entry direction from the executable PineScript conditions."""
    if (
        proximity
        and close > ema_fast
        and _crossover(previous_k, oversold, k, oversold)
        and ema_fast > ema_slow
        and histogram >= 0.0
    ):
        return "LONG"
    if (
        proximity
        and close < ema_fast
        and _crossunder(previous_k, overbought, k, overbought)
        and ema_fast < ema_slow
        and histogram <= 0.0
    ):
        return "SHORT"
    return None


def exit_triggered(
    *,
    position: str,
    entry: float,
    high: float,
    low: float,
    tick_size: float,
    take_profit_ticks: int,
    stop_loss_ticks: int,
) -> bool:
    """Return whether the armed tick-distance profit or loss exit was reached."""
    if position == "LONG":
        return low <= entry - stop_loss_ticks * tick_size or high >= entry + take_profit_ticks * tick_size
    if position == "SHORT":
        return high >= entry + stop_loss_ticks * tick_size or low <= entry - take_profit_ticks * tick_size
    return False


class _RollingSma:
    """Maintain a fixed-size simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _Macd:
    """Calculate the FMZ MACD line, signal line, and histogram."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self.fast = ExponentialMovingAverage(fast)
        self.slow = ExponentialMovingAverage(slow)
        self.signal = ExponentialMovingAverage(signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def histogram(self) -> float:
        return self.line - self.signal.value

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class _StochasticK:
    """Calculate PineScript stoch followed by a three-period simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.highs: deque[float] = deque(maxlen=period)
        self.lows: deque[float] = deque(maxlen=period)
        self.average = _RollingSma(3)

    @property
    def initialized(self) -> bool:
        return len(self.highs) == self.period and self.average.initialized

    @property
    def value(self) -> float:
        return self.average.value

    def update_raw(self, close: float, high: float, low: float) -> None:
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.period:
            return
        lowest = min(self.lows)
        span = max(self.highs) - lowest
        raw = 0.0 if span == 0.0 else 100.0 * (close - lowest) / span
        self.average.update_raw(raw)

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.average.reset()


class DualMovingAverageMacdShortTermConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual-EMA, stochastic, and MACD strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 100
    stochastic_length: PositiveInt = 4
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 10
    take_profit_ticks: PositiveInt = 200
    stop_loss_ticks: PositiveInt = 200
    warmup_days: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.45


class DualMovingAverageMacdShortTerm(Strategy):
    """Bar-based migration of FMZ strategy 428811.

    Strategy Refactor V3 (2026-09-25): openings use the shared managed capital
    fraction with the Runtime exposure snapshot instead of the fixed quantity.
    The source one-order netting reversal (2x quantity) becomes close-then-open:
    the opposite position closes reduce-only first and the new side opens in
    ``on_position_closed`` only once flat with no pending orders. The armed
    tick-distance exits are kept; an added always-on ``stop_loss_pct`` stop from
    the actual average fill latches a reduce-only close until flat.
    """

    def __init__(self, config: DualMovingAverageMacdShortTermConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.oversold >= config.overbought:
            raise ValueError("Oversold threshold must be less than overbought threshold")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.ema_fast = ExponentialMovingAverage(config.ema_fast_length)
        self.ema_slow = ExponentialMovingAverage(config.ema_slow_length)
        self.stochastic = _StochasticK(config.stochastic_length)
        self.macd = _Macd(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.closes: deque[float] = deque(maxlen=6)
        self.highs: deque[float] = deque(maxlen=6)
        self.lows: deque[float] = deque(maxlen=6)
        self.previous_ema_fast: float | None = None
        self.previous_k: float | None = None
        self.exit_armed = False
        self.arm_next_position = False
        self.last_position = "FLAT"
        self._exit_pending = False
        self._pending_entry: OrderSide | None = None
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)
        self.ema_fast.update_raw(close)
        self.ema_slow.update_raw(close)
        self.stochastic.update_raw(close, high, low)
        self.macd.update_raw(close)
        if not self._indicators_ready():
            return

        ema_fast = self.ema_fast.value
        k = self.stochastic.value
        previous_ema_fast = self.previous_ema_fast
        previous_k = self.previous_k
        self.previous_ema_fast = ema_fast
        self.previous_k = k
        if previous_ema_fast is None or previous_k is None:
            return

        proximity, touch = self._proximity(previous_ema_fast, ema_fast)
        if not trade:
            return
        self._last_close = close
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry = None
        if self._risk_exit_or_latch(bar):
            return
        position = self._position()
        if position != self.last_position:
            if position == "FLAT":
                self.exit_armed = False
            else:
                self.exit_armed = self.arm_next_position
            self.arm_next_position = False
            self.last_position = position
        if self._has_pending_orders():
            return
        if position != "FLAT" and self.exit_armed and self._exit_hit(bar, position):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if position != "FLAT" and touch:
            self.exit_armed = True

        direction = fmz_signal(
            proximity=proximity,
            close=close,
            ema_fast=ema_fast,
            ema_slow=self.ema_slow.value,
            previous_k=previous_k,
            k=k,
            histogram=self.macd.histogram,
            oversold=self.config.oversold,
            overbought=self.config.overbought,
        )
        if direction is not None and direction != position:
            self.arm_next_position = touch
            self._submit_target(direction, reversing=position != "FLAT")

    def _indicators_ready(self) -> bool:
        return (
            len(self.closes) == 6
            and self.ema_fast.initialized
            and self.ema_slow.initialized
            and self.stochastic.initialized
            and self.macd.initialized
        )

    def _proximity(self, previous_ema: float, ema: float) -> tuple[bool, bool]:
        condition_over = any(
            _crossover(self.closes[-2 - shift], previous_ema, self.closes[-1 - shift], ema)
            for shift in range(5)
        )
        condition_under = _cross(
            self.closes[-6],
            previous_ema,
            self.closes[-5],
            ema,
        ) or any(
            _crossunder(self.closes[-2 - shift], previous_ema, self.closes[-1 - shift], ema)
            for shift in range(4)
        )
        touch = any(
            _cross(self.lows[-2 - shift], previous_ema, self.lows[-1 - shift], ema)
            or _cross(self.highs[-2 - shift], previous_ema, self.highs[-1 - shift], ema)
            for shift in range(1, 5)
        )
        return condition_over or condition_under or touch, touch

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _risk_exit_or_latch(self, bar: Bar) -> bool:
        """Run the percent stop and the persistent exit latch; return True when handled."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar, is_long=is_long, is_short=is_short):
            self._latch_risk_exit(is_long or is_short)
            return True
        return False

    def _stop_breached(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        """Return whether a completed bar traded through the percent stop of the actual fill."""
        if not is_long and not is_short:
            return False
        average = self._average_entry()
        if average is None:
            # Position without a known fill (restart/external): exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _latch_risk_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _target(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        """Close-then-open: an opposite position is closed reduce-only before any opening."""
        if in_position:
            self._pending_entry = side
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._pending_entry = None
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the account is flat with no pending orders."""
        side = self._pending_entry
        if side is None or self._exit_pending or self._last_close is None:
            return
        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending_orders()
        ):
            return
        self._pending_entry = None
        self._enter(side, self._last_close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _exit_hit(self, bar: Bar, position: str) -> bool:
        assert self.instrument is not None
        entry = self._entry_price()
        if entry is None:
            return False
        tick = self.instrument.price_increment.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        return exit_triggered(
            position=position,
            entry=entry,
            high=high,
            low=low,
            tick_size=tick,
            take_profit_ticks=self.config.take_profit_ticks,
            stop_loss_ticks=self.config.stop_loss_ticks,
        )

    def _submit_target(self, direction: str, *, reversing: bool) -> None:
        """Open flat, or close the opposite side reduce-only before reopening."""
        assert self._last_close is not None
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._target(side, self._last_close, in_position=reversing)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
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

    def on_stop(self) -> None:
        self._exit_pending = False
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema_fast.reset()
        self.ema_slow.reset()
        self.stochastic.reset()
        self.macd.reset()
        self.closes.clear()
        self.highs.clear()
        self.lows.clear()
        self.previous_ema_fast = None
        self.previous_k = None
        self.exit_armed = False
        self.arm_next_position = False
        self.last_position = "FLAT"
        self._exit_pending = False
        self._pending_entry = None
        self._last_close = None
