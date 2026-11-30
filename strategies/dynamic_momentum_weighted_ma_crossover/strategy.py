from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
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


STRATEGY_SLUG = "dynamic-momentum-weighted-ma-crossover"


class EntryKind(Enum):
    """Identify the source entry so its matching exit can be preserved."""

    CROSSOVER = "crossover"
    LOWER_BREAKOUT = "lower_breakout"


def select_entry(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    hlc3: float,
    inner_high: float,
    low: float,
    break_low: float,
) -> EntryKind | None:
    """Return the first source entry accepted under no-pyramiding semantics."""
    crossed_up = previous_fast <= previous_slow and fast > slow
    if crossed_up and hlc3 < inner_high:
        return EntryKind.CROSSOVER
    if low <= break_low:
        return EntryKind.LOWER_BREAKOUT
    return None


def should_exit(
    entry_kind: EntryKind,
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    high: float,
) -> bool:
    """Return whether the matching Pine entry ID receives its close signal."""
    if entry_kind is EntryKind.CROSSOVER:
        return previous_slow <= previous_fast and slow > fast
    return high > fast


class MomentumAdjustedEma:
    """Compute the source MAEMA formula from completed scalar samples."""

    _GOLDEN_RATIO = (1.0 + sqrt(5.0)) / 2.0

    def __init__(self, period: int) -> None:
        self.period = period
        self.momentum_period = round(period / self._GOLDEN_RATIO)
        self.probability_length = period / self._GOLDEN_RATIO / self._GOLDEN_RATIO
        self.probability_period = round(self.probability_length)
        history_size = max(2 * self.momentum_period + 1, self.probability_period + 1)
        self._sources: deque[float] = deque(maxlen=history_size)
        self._ema: float | None = None
        self._adjusted_samples = 0

    @property
    def initialized(self) -> bool:
        return self._adjusted_samples >= self.period

    @property
    def has_value(self) -> bool:
        return self._ema is not None

    @property
    def value(self) -> float:
        if self._ema is None:
            raise RuntimeError("MAEMA has no value before sufficient source history")
        return self._ema

    def update(self, source: float) -> None:
        self._sources.append(source)
        required = max(2 * self.momentum_period + 1, self.probability_period + 1)
        if len(self._sources) < required:
            return

        values = list(self._sources)
        momentum = values[-1] - values[-1 - self.momentum_period]
        previous_momentum = (
            values[-1 - self.momentum_period]
            - values[-1 - 2 * self.momentum_period]
        )
        positive_changes = sum(
            1
            for index in range(len(values) - self.probability_period, len(values))
            if values[index] > values[index - 1]
        )
        adjusted = source + (momentum + (momentum - previous_momentum) * 0.5) * (
            positive_changes / self.probability_length
        )
        alpha = 2.0 / (self.period + 1.0)
        self._ema = adjusted if self._ema is None else alpha * adjusted + (1.0 - alpha) * self._ema
        self._adjusted_samples += 1

    def reset(self) -> None:
        self._sources.clear()
        self._ema = None
        self._adjusted_samples = 0


class BollingerLevels:
    """Return the source basis and population-deviation levels."""

    def __init__(self, period: int, use_ema: bool) -> None:
        self.period = period
        self.use_ema = use_ema
        self._values: deque[float] = deque(maxlen=period)
        self._ema: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    def update(self, value: float) -> None:
        self._values.append(value)
        alpha = 2.0 / (self.period + 1.0)
        self._ema = value if self._ema is None else alpha * value + (1.0 - alpha) * self._ema

    def levels(self, inner_multiplier: float, breakout_multiplier: float) -> tuple[float, float]:
        """Return ``(inner_high, break_low)`` for the latest completed bar."""
        if not self.initialized:
            raise RuntimeError("Bollinger levels require a complete rolling window")
        values = list(self._values)
        mean = sum(values) / self.period
        basis = self._ema if self.use_ema else mean
        assert basis is not None
        deviation = sqrt(sum((value - mean) ** 2 for value in values) / self.period)
        return basis + inner_multiplier * deviation, basis - breakout_multiplier * deviation

    def reset(self) -> None:
        self._values.clear()
        self._ema = None


class DynamicMomentumWeightedMaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 438468 on completed one-hour bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 80
    slow_period: PositiveInt = 144
    bollinger_period: PositiveInt = 80
    bollinger_multiplier: PositiveFloat = 1.0
    breakout_multiplier: PositiveFloat = 3.0
    use_ema_basis: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.9e-05


class DynamicMomentumWeightedMaCrossover(Strategy):
    """Trade the two long-only entry lifecycles from FMZ strategy 438468.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (current equity, gross position, reserved opening orders).
    The source fixed one-unit quantity is replaced by ``order_fraction`` of
    ``initial_capital x leverage``. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar low breaches the percentage below
    the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending. Entry-specific source exits are unchanged.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DynamicMomentumWeightedMaCrossoverConfig) -> None:
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_ma = MomentumAdjustedEma(config.fast_period)
        self.slow_ma = MomentumAdjustedEma(config.slow_period)
        self.bollinger = BollingerLevels(config.bollinger_period, config.use_ema_basis)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.active_entry_kind: EntryKind | None = None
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_fast = self.previous_fast
        previous_slow = self.previous_slow
        self._update_indicators(bar)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(is_long):
                return
            is_long = False

        if previous_fast is None or previous_slow is None or not self._indicators_initialized():
            return

        has_pending = self._has_pending_orders()
        if not is_long and not has_pending:
            self.active_entry_kind = None

        if is_long:
            if self.active_entry_kind is not None and should_exit(
                self.active_entry_kind,
                previous_fast,
                previous_slow,
                self.fast_ma.value,
                self.slow_ma.value,
                bar.high.as_double(),
            ):
                self._close_position()
            return

        if has_pending:
            return
        inner_high, break_low = self.bollinger.levels(
            self.config.bollinger_multiplier,
            self.config.breakout_multiplier,
        )
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        entry_kind = select_entry(
            previous_fast,
            previous_slow,
            self.fast_ma.value,
            self.slow_ma.value,
            (high + low + close) / 3.0,
            inner_high,
            low,
            break_low,
        )
        if entry_kind is not None:
            self._submit_entry(entry_kind, close)

    def _update_indicators(self, bar: Bar) -> None:
        if self.fast_ma.has_value:
            self.previous_fast = self.fast_ma.value
        if self.slow_ma.has_value:
            self.previous_slow = self.slow_ma.value
        self.fast_ma.update(bar.high.as_double())
        close = bar.close.as_double()
        self.slow_ma.update(close)
        self.bollinger.update(close)

    def _indicators_initialized(self) -> bool:
        return self.fast_ma.initialized and self.slow_ma.initialized and self.bollinger.initialized

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stop_hit(self, low: float) -> bool:
        """Return whether a completed bar low breaches the stop from the actual fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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
        self.active_entry_kind = None
        return False

    def _submit_entry(self, entry_kind: EntryKind, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.active_entry_kind = entry_kind
        self.submit_order(order)

    def _quantity(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume a flat account."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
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

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        if self.instrument is not None:
            self._close_position()
            self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ma.reset()
        self.slow_ma.reset()
        self.bollinger.reset()
        self.previous_fast = None
        self.previous_slow = None
        self.active_entry_kind = None
        self._exit_pending = False
