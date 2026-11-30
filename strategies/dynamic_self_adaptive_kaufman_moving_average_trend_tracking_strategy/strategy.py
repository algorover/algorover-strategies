from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-self-adaptive-kaufman-moving-average-trend-tracking-strategy"


PositionSide = Literal[-1, 0, 1]


class KaufmanMovingAverage:
    """Calculate the FMZ source KAMA from confirmed closes."""

    def __init__(self, length: int, fast_length: int, slow_length: int) -> None:
        if length <= 0 or fast_length <= 0 or slow_length <= 0:
            raise ValueError("KAMA periods must be positive")
        self.length = length
        self.fast_alpha = 2.0 / (fast_length + 1.0)
        self.slow_alpha = 2.0 / (slow_length + 1.0)
        self.value: float | None = None
        self._prices: deque[float] = deque(maxlen=length + 1)
        self._changes: deque[float] = deque(maxlen=length)

    def update(self, close: float) -> float | None:
        """Update one close and return None until the source lookback is full."""
        previous_close = self._prices[-1] if self._prices else None
        self._prices.append(close)
        if previous_close is not None:
            self._changes.append(abs(close - previous_close))
        if len(self._prices) < self.length + 1 or len(self._changes) < self.length:
            return None

        volatility = sum(self._changes)
        efficiency_ratio = abs(close - self._prices[0]) / volatility if volatility != 0.0 else 0.0
        alpha = (
            efficiency_ratio * (self.fast_alpha - self.slow_alpha) + self.slow_alpha
        ) ** 2
        self.value = close if self.value is None else alpha * close + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prices.clear()
        self._changes.clear()


class AverageTrueRange:
    """Calculate Wilder ATR with the source period and bar-close semantics."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._initial_values: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        """Update one bar and return the current Wilder ATR value."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._initial_values.append(true_range)
            if len(self._initial_values) < self.period:
                return None
            self.value = sum(self._initial_values) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._initial_values.clear()


def fmz_pip_distance(atr: float, tick_size: float) -> float:
    """Return the source getPips result for ATR multiplied by 0.1."""
    if tick_size <= 0.0:
        raise ValueError("Tick size must be positive")
    raw_distance = atr * 0.1
    return round(raw_distance / (tick_size * tick_size)) * tick_size


def source_target_side(
    *,
    current_side: PositionSide,
    is_green: bool,
    crossed_above_stop: bool,
    crossed_below_stop: bool,
) -> PositionSide:
    """Return the end-of-bar target implied by the source exit and entry order."""
    if is_green and current_side <= 0:
        return 1
    if not is_green and current_side >= 0:
        return -1
    if current_side < 0 and crossed_above_stop:
        return 0
    if current_side > 0 and crossed_below_stop:
        return 0
    return current_side


class DynamicSelfAdaptiveKaufmanTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 442859."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    fast_length: PositiveInt = 2
    slow_length: PositiveInt = 30
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.8e-05


class DynamicSelfAdaptiveKaufmanTrendStrategy(Strategy):
    """Follow the two-bar KAMA direction and preserve the source stop state.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the former fixed one-unit size maps to ``order_fraction``).
    A target on the opposite side no longer submits one quantity-expanded netting order:
    it closes the open position reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with no pending orders. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price; stop and source target-zero exits
    latch (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicSelfAdaptiveKaufmanTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.kama = KaufmanMovingAverage(config.length, config.fast_length, config.slow_length)
        self.atr = AverageTrueRange(14)
        self._kama_history: deque[float] = deque(maxlen=3)
        self._psl: float | None = None
        self._last_psl: float | None = None
        self._previous_kama: float | None = None
        self._previous_psl: float | None = None
        self._side: PositionSide = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if allow_orders:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            in_position = is_long or is_short
            stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
            if (self._exit_pending or stop_hit) and self._latch_exit(in_position):
                allow_orders = False
        atr = self.atr.update(high, low, close)
        current_kama = self.kama.update(close)
        if current_kama is None:
            return

        self._kama_history.append(current_kama)
        if len(self._kama_history) < 3 or atr is None:
            self._previous_kama = current_kama
            self._previous_psl = self._psl
            return

        is_green = (current_kama - self._kama_history[0]) / 2.0 > 0.0
        tick_size = self.instrument.price_increment.as_double() if self.instrument is not None else 1.0
        pip_distance = fmz_pip_distance(atr, tick_size)
        if self._psl is None:
            self._psl = close + pip_distance if is_green else close - pip_distance

        crossed_above = (
            self._previous_kama is not None
            and self._previous_psl is not None
            and self._previous_kama <= self._previous_psl
            and current_kama > self._psl
        )
        crossed_below = (
            self._previous_kama is not None
            and self._previous_psl is not None
            and self._previous_kama >= self._previous_psl
            and current_kama < self._psl
        )
        target = source_target_side(
            current_side=self._side,
            is_green=is_green,
            crossed_above_stop=crossed_above,
            crossed_below_stop=crossed_below,
        )
        if allow_orders and target != self._side:
            self._submit_market_target(target, close)
            self._side = target

        if (self._last_psl is None or current_kama >= self._last_psl) and current_kama > self._psl:
            self._psl += pip_distance
            self._last_psl = self._psl
        if (self._last_psl is None or current_kama <= self._last_psl) and current_kama < self._psl:
            self._psl -= pip_distance
            self._last_psl = self._psl
        self._previous_kama = current_kama
        self._previous_psl = self._psl

    def _submit_market_target(self, target: PositionSide, price: float) -> None:
        """Move the actual position toward the source target without netting reversals."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if target == 0:
            if is_long or is_short:
                self._latch_exit(True)
            return
        side = OrderSide.BUY if target > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long or is_short or self._has_pending_orders():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.kama.reset()
        self.atr.reset()
        self._kama_history.clear()
        self._psl = None
        self._last_psl = None
        self._previous_kama = None
        self._previous_psl = None
        self._side = 0
        self._exit_pending = False
        self._deferred_entry = None
