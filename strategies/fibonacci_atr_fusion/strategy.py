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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fibonacci-atr-fusion"


PositionSide = Literal[-1, 0, 1]
TradingDirection = Literal["Long", "Short", "Both"]


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class FibonacciPressure:
    """Return the current and previous smoothed Fibonacci pressure values."""

    PERIODS = (8, 13, 21, 34, 55)
    WEIGHTS = (5.0, 4.0, 3.0, 2.0, 1.0)

    def __init__(self, smoothing_period: int = 3) -> None:
        if smoothing_period <= 0:
            raise ValueError("smoothing_period must be positive")
        self.smoothing_period = smoothing_period
        self._bp: deque[float] = deque(maxlen=max(self.PERIODS))
        self._tr: deque[float] = deque(maxlen=max(self.PERIODS))
        self._weighted: deque[float] = deque(maxlen=smoothing_period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, float | None]:
        previous_value = self.value
        if self._previous_close is None:
            self._previous_close = close
            return previous_value, self.value

        true_low = min(low, self._previous_close)
        true_high = max(high, self._previous_close)
        self._bp.append(close - true_low)
        self._tr.append(true_high - true_low)
        self._previous_close = close

        if len(self._bp) < max(self.PERIODS):
            return previous_value, self.value

        ratios: list[float] = []
        for period in self.PERIODS:
            total_range = sum(list(self._tr)[-period:])
            if total_range == 0.0:
                return previous_value, self.value
            ratios.append(100.0 * sum(list(self._bp)[-period:]) / total_range)
        weighted_value = sum(
            weight * ratio for weight, ratio in zip(self.WEIGHTS, ratios, strict=True)
        ) / sum(self.WEIGHTS)
        self._weighted.append(weighted_value)
        if len(self._weighted) == self.smoothing_period:
            self.value = sum(self._weighted) / self.smoothing_period
        return previous_value, self.value

    def reset(self) -> None:
        self._bp.clear()
        self._tr.clear()
        self._weighted.clear()
        self._previous_close = None
        self.value = None


def crossed_above(previous: float | None, current: float | None, level: float) -> bool:
    """Match Pine crossover semantics after indicator warm-up."""
    return previous is not None and current is not None and previous <= level < current


def crossed_below(previous: float | None, current: float | None, level: float) -> bool:
    """Match Pine crossunder semantics after indicator warm-up."""
    return previous is not None and current is not None and previous >= level > current


def desired_side(
    *,
    previous: float | None,
    current: float | None,
    current_side: PositionSide,
    trading_direction: TradingDirection,
    long_entry_threshold: float,
    short_entry_threshold: float,
    long_exit_threshold: float,
    short_exit_threshold: float,
) -> PositionSide | None:
    """Return the requested side, zero for an exit, or None for no action."""
    long_enabled = trading_direction in ("Long", "Both")
    short_enabled = trading_direction in ("Short", "Both")
    if long_enabled and crossed_above(previous, current, long_entry_threshold):
        return 1
    if short_enabled and crossed_below(previous, current, short_entry_threshold):
        return -1
    if current_side == 1 and long_enabled and crossed_below(previous, current, long_exit_threshold):
        return 0
    if current_side == -1 and short_enabled and crossed_above(previous, current, short_exit_threshold):
        return 0
    return None


class FibonacciAtrFusionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ 473263 daily strategy defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    trading_direction: TradingDirection = "Both"
    long_entry_threshold: float = 58.0
    short_entry_threshold: float = 42.0
    long_exit_threshold: float = 42.0
    short_exit_threshold: float = 58.0
    use_take_profit: bool = False
    tp1_atr: PositiveFloat = 3.0
    tp2_atr: PositiveFloat = 8.0
    tp3_atr: PositiveFloat = 14.0
    tp1_percent: float = 12.0
    tp2_percent: float = 12.0
    tp3_percent: float = 12.0
    smoothing_period: PositiveInt = 3
    atr_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    warmup_days: PositiveInt = 60
    trade_start_ns: PositiveInt = 1


class FibonacciAtrFusionStrategy(Strategy):
    """Trade daily Fibonacci pressure crosses with optional ATR profit limits.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the source's
    percent-of-equity size maps to ``order_fraction`` of ``initial_capital``).
    Every entry cancels working orders first; a reversal closes the open side
    reduce-only and opens only once flat with no working orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average fill, then
    latches (cancel open orders, keep closing) until flat with nothing pending.
    A net position without a strategy position record (e.g. after a restart) is
    closed. Optional take-profit limits stay reduce-only partial exits.
    """

    def __init__(self, config: FibonacciAtrFusionConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        for percent in (config.tp1_percent, config.tp2_percent, config.tp3_percent):
            if not 0.0 <= percent <= 100.0:
                raise ValueError("take-profit percentages must be in [0, 100]")
        self.instrument: Instrument | None = None
        self.pressure = FibonacciPressure(config.smoothing_period)
        self.atr = WilderAtr(config.atr_period)
        self._pending_entry_order_id = None
        self._pending_target: PositionSide = 0
        self._pending_atr: float | None = None
        self._pending_open: tuple[PositionSide, float, float | None] | None = None
        self._exit_pending = False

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
        atr_value = self.atr.update(high, low, close)
        previous, current = self.pressure.update(high, low, close)
        if not allow_orders:
            return

        # An opening that could not start before the next bar is stale.
        self._pending_open = None
        current_side = self._current_side()
        if self._exit_pending or (
            current_side != 0 and self._stop_hit(high, low, is_long=current_side == 1)
        ):
            self._run_exit_latch(current_side != 0)
            return
        target = desired_side(
            previous=previous,
            current=current,
            current_side=current_side,
            trading_direction=self.config.trading_direction,
            long_entry_threshold=self.config.long_entry_threshold,
            short_entry_threshold=self.config.short_entry_threshold,
            long_exit_threshold=self.config.long_exit_threshold,
            short_exit_threshold=self.config.short_exit_threshold,
        )
        if target is None or target == current_side:
            return

        self.cancel_all_orders(self.config.instrument_id)
        if target == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        # Open only once flat with no working orders; close the opposite side first.
        self._pending_open = (target, close, atr_value)
        if current_side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._try_pending_open()

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_quantity(self) -> float:
        return sum(position.quantity.as_double() for position in self._open_positions())

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average fill; fail closed without a position record."""
        entry = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_open = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_open()

    def on_order_canceled(self, event) -> None:
        self._try_pending_open()

    def _try_pending_open(self) -> None:
        pending = self._pending_open
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_open = None
        self._submit_entry(*pending)

    def _submit_entry(self, target: PositionSide, price: float, atr_value: float | None) -> None:
        """Submit a managed market entry and retain fill context for optional profit limits."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self._pending_entry_order_id = order.client_order_id
        self._pending_target = target
        self._pending_atr = atr_value
        self.submit_order(order)

    def _qty(self, price: float) -> Quantity | None:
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

    def on_order_filled(self, event) -> None:
        """Attach source-configured reduce-only limits after the entry fill."""
        if event.client_order_id != self._pending_entry_order_id:
            return
        target = self._pending_target
        atr_value = self._pending_atr
        self._pending_entry_order_id = None
        self._pending_target = 0
        self._pending_atr = None
        if not self.config.use_take_profit or atr_value is None or target == 0:
            return
        self._submit_take_profits(target, event.last_px.as_double(), atr_value)

    def _submit_take_profits(self, target: PositionSide, entry_price: float, atr_value: float) -> None:
        """Submit three independent limits; the unreserved remainder exits by signal."""
        assert self.instrument is not None
        levels = (self.config.tp1_atr, self.config.tp2_atr, self.config.tp3_atr)
        percentages = (
            self.config.tp1_percent,
            self.config.tp2_percent,
            self.config.tp3_percent,
        )
        open_quantity = self._open_quantity()
        for level, percentage in zip(levels, percentages, strict=True):
            raw_quantity = open_quantity * float(percentage) / 100.0
            raw_price = entry_price + target * float(level) * atr_value
            try:
                quantity = self.instrument.make_qty(raw_quantity, round_down=True)
                price = self.instrument.make_price(raw_price)
            except ValueError:
                self.log.warning("Take-profit price or quantity violates instrument precision")
                continue
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if target == 1 else OrderSide.BUY,
                quantity=quantity,
                price=price,
                reduce_only=True,
            )
            self.submit_order(order)

    def on_stop(self) -> None:
        self._pending_open = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.pressure.reset()
        self.atr.reset()
        self._pending_entry_order_id = None
        self._pending_target = 0
        self._pending_atr = None
        self._pending_open = None
        self._exit_pending = False
