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
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "threefold-overlapping-supertrend"


class WilderAverage:
    """Calculate Pine-style RMA with an SMA seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineSupertrend:
    """Reproduce the line returned by Pine's `ta.supertrend` function."""

    def __init__(self, factor: float, atr_period: int) -> None:
        if factor <= 0:
            raise ValueError("Supertrend factor must be positive")
        self.factor = factor
        self.atr = WilderAverage(atr_period)
        self.previous_close: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.previous_direction: int | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(true_range, abs(high - self.previous_close), abs(low - self.previous_close))
        atr = self.atr.update(true_range)
        if atr is None:
            self.previous_close = close
            return None

        midpoint = (high + low) / 2.0
        upper = midpoint + self.factor * atr
        lower = midpoint - self.factor * atr
        if self.previous_upper is not None and self.previous_lower is not None:
            if not (upper < self.previous_upper or self.previous_close > self.previous_upper):
                upper = self.previous_upper
            if not (lower > self.previous_lower or self.previous_close < self.previous_lower):
                lower = self.previous_lower

        if self.previous_direction is None:
            direction = 1
        elif self.previous_direction == 1:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1

        self.value = lower if direction == -1 else upper
        self.previous_close = close
        self.previous_upper = upper
        self.previous_lower = lower
        self.previous_direction = direction
        return self.value


def source_signal(
    close: float,
    previous_close: float | None,
    lines: tuple[float | None, float | None, float | None],
    previous_lines: tuple[float | None, float | None, float | None],
) -> str | None:
    """Return the source entry side, including its first-line crossover test."""
    if previous_close is None or any(line is None for line in lines + previous_lines):
        return None
    current = tuple(float(line) for line in lines if line is not None)
    previous = tuple(float(line) for line in previous_lines if line is not None)
    if close > max(current) and previous_close <= previous[0]:
        return "LONG"
    if close < min(current) and previous_close >= previous[0]:
        return "SHORT"
    return None


def source_exit_flags(
    close: float,
    previous_lines: tuple[float | None, float | None, float | None],
) -> tuple[bool, bool]:
    """Return `(exit_long, exit_short)` from the source's lagged line tests."""
    if any(line is None for line in previous_lines):
        return False, False
    lines = tuple(float(line) for line in previous_lines if line is not None)
    return close < max(lines), close > min(lines)


class ThreefoldOverlappingSupertrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 442809 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period_1: PositiveInt = 10
    factor_1: PositiveFloat = 3.0
    atr_period_2: PositiveInt = 14
    factor_2: PositiveFloat = 2.0
    atr_period_3: PositiveInt = 20
    factor_3: PositiveFloat = 2.5
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000733596


class ThreefoldOverlappingSupertrendStrategy(Strategy):
    """Threefold Supertrend strategy migrated from FMZ 442809 on hourly bars.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); entries happen only when flat
    with no pending orders. The legacy fixed quantity of 1 maps to leverage 10 x
    order_fraction 0.000061133 (1 x 61.133 median HYPEUSDT daily close,
    2026-05-22..2026-08-20, over 100000 x 10). The source's unconditional per-bar
    reduce-only close of any open position (including one found after a restart) is the
    loss exit: no position is held past the next completed bar. Shutdown cancels orders
    and closes reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and shutdown close.
    """

    def __init__(self, config: ThreefoldOverlappingSupertrendStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrends = (
            PineSupertrend(config.factor_1, config.atr_period_1),
            PineSupertrend(config.factor_2, config.atr_period_2),
            PineSupertrend(config.factor_3, config.atr_period_3),
        )
        self.previous_close: float | None = None
        self.previous_lines: tuple[float | None, float | None, float | None] = (None, None, None)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        lines = tuple(indicator.update(high, low, close) for indicator in self.supertrends)
        signal = source_signal(close, self.previous_close, lines, self.previous_lines)
        # Evaluate the lagged exits for parity; the source's later close_all call dominates them.
        _exit_long, _exit_short = source_exit_flags(close, self.previous_lines)
        self.previous_close = close
        self.previous_lines = lines
        if not allow_orders or self._has_pending_orders():
            return

        # The source calls close_all on every bar, so an existing position is always flattened first.
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal is not None:
            self._enter(signal, close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, signal: str, price: float) -> bool:
        """Submit a managed-size source-direction market entry from a flat position."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if signal == "LONG" else OrderSide.SELL,
                quantity=quantity,
            )
        )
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
        self.unsubscribe_bars(self.signal_bar_type)
