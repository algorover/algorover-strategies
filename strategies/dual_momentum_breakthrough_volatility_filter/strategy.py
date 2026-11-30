from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC
from datetime import date
from datetime import datetime
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-momentum-breakthrough-volatility-filter"


class ExponentialMovingAverage:
    """Calculate the recursive EMA used by the source indicators."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Consume one value and return the updated EMA."""
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class SimpleMovingAverage:
    """Calculate a fixed-window arithmetic moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: list[float] = []

    def update(self, value: float) -> float | None:
        """Consume one value and return an average after the window initializes."""
        self.values.append(value)
        if len(self.values) > self.period:
            self.values.pop(0)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period


class PineRma:
    """Calculate Pine Script RMA with an SMA seed and recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed_values: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the RMA after initialization."""
        if self.value is None:
            self.seed_values.append(value)
            if len(self.seed_values) < self.period:
                return None
            self.value = sum(self.seed_values) / self.period
            self.seed_values.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


@dataclass
class DailyBarState:
    """Hold the UTC daily OHLC values assembled from completed hourly bars."""

    day: date
    high: float
    low: float
    close: float


class DailyVolatilityFilter:
    """Reproduce confirmed daily ATR percentage and its daily moving average."""

    def __init__(self, atr_lookback: int, ma_type: str, ma_length: int) -> None:
        self.atr = PineRma(atr_lookback)
        self.ma = ExponentialMovingAverage(ma_length) if ma_type == "EMA" else SimpleMovingAverage(ma_length)
        self.current_day: DailyBarState | None = None
        self.previous_daily_close: float | None = None
        self.confirmed_atr: float | None = None
        self.confirmed_ma: float | None = None

    def update(self, occurred_at: datetime, high: float, low: float, close: float) -> tuple[float | None, float | None]:
        """Consume an hourly bar and return the last confirmed ``(ATR, ATR-percent MA)``."""
        current_date = occurred_at.date()
        if self.current_day is None:
            self.current_day = DailyBarState(current_date, high, low, close)
        elif current_date == self.current_day.day:
            self.current_day.high = max(self.current_day.high, high)
            self.current_day.low = min(self.current_day.low, low)
            self.current_day.close = close
        else:
            self._confirm_current_day()
            self.current_day = DailyBarState(current_date, high, low, close)
        return self.confirmed_atr, self.confirmed_ma

    def _confirm_current_day(self) -> None:
        """Finalize one daily bar and update the source daily volatility series."""
        assert self.current_day is not None
        if self.previous_daily_close is None:
            true_range = self.current_day.high - self.current_day.low
        else:
            true_range = max(
                self.current_day.high - self.current_day.low,
                abs(self.current_day.high - self.previous_daily_close),
                abs(self.current_day.low - self.previous_daily_close),
            )
        self.previous_daily_close = self.current_day.close
        atr = self.atr.update(true_range)
        if atr is None or self.current_day.close == 0.0:
            return
        self.confirmed_atr = atr
        atr_percent = atr / self.current_day.close * 100.0
        self.confirmed_ma = self.ma.update(atr_percent)


@dataclass(frozen=True)
class SignalDecision:
    """Return the completed-bar entry, exit, and volatility-filter state."""

    enter_long: bool
    exit_long: bool
    atr_percent: float | None
    volatility_ma: float | None


class SignalEngine:
    """Evaluate hourly DEMA/EMA crossovers with the confirmed daily ATR filter."""

    def __init__(
        self,
        dema_length: int,
        ema_length: int,
        atr_lookback: int,
        volatility_ma_type: str,
        volatility_ma_length: int,
    ) -> None:
        self.dema_first = ExponentialMovingAverage(dema_length)
        self.dema_second = ExponentialMovingAverage(dema_length)
        self.ema = ExponentialMovingAverage(ema_length)
        self.daily_filter = DailyVolatilityFilter(atr_lookback, volatility_ma_type, volatility_ma_length)
        self.previous_dema: float | None = None
        self.previous_ema: float | None = None

    def update(self, occurred_at: datetime, high: float, low: float, close: float) -> SignalDecision:
        """Consume one completed hourly bar and return source-compatible signals."""
        first = self.dema_first.update(close)
        dema = 2.0 * first - self.dema_second.update(first)
        ema = self.ema.update(close)
        daily_atr, volatility_ma = self.daily_filter.update(occurred_at, high, low, close)
        crossed_above = (
            self.previous_dema is not None
            and self.previous_ema is not None
            and self.previous_dema <= self.previous_ema
            and dema > ema
        )
        crossed_below = (
            self.previous_dema is not None
            and self.previous_ema is not None
            and self.previous_dema >= self.previous_ema
            and dema < ema
        )
        self.previous_dema = dema
        self.previous_ema = ema
        atr_percent = None if daily_atr is None or close == 0.0 else daily_atr / close * 100.0
        volatility_allowed = atr_percent is not None and volatility_ma is not None and atr_percent < volatility_ma
        return SignalDecision(crossed_above and volatility_allowed, crossed_below, atr_percent, volatility_ma)


@dataclass(frozen=True)
class PositionDecision:
    """Return the position action and stop state carried into the next bar."""

    action: str | None
    trailing_stop: float | None
    entry_price: float | None


def decide_position_action(
    signal: SignalDecision,
    position_open: bool,
    bar_open: float,
    high: float,
    low: float,
    close: float,
    trailing_stop: float | None,
    entry_price: float | None,
    trailing_stop_pct: float,
    take_profit_pct: float,
) -> PositionDecision:
    """Apply the source single-long lifecycle using completed-bar OHLC values."""
    if not position_open:
        if signal.enter_long:
            return PositionDecision("ENTER", None, None)
        return PositionDecision(None, None, None)

    effective_entry = bar_open if entry_price is None else entry_price
    effective_stop = effective_entry * (1.0 - trailing_stop_pct / 100.0) if trailing_stop is None else trailing_stop
    take_profit = effective_entry * (1.0 + take_profit_pct / 100.0)
    if low <= effective_stop or high >= take_profit or signal.exit_long:
        return PositionDecision("EXIT", effective_stop, effective_entry)
    candidate_stop = close * (1.0 - trailing_stop_pct / 100.0)
    return PositionDecision(None, max(effective_stop, candidate_stop), effective_entry)


class DualMomentumBreakthroughVolatilityFilterStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving the representable defaults of FMZ strategy 436217."""

    instrument_id: InstrumentId
    bar_type: BarType
    dema_length: PositiveInt = 10
    ema_length: PositiveInt = 25
    atr_lookback: PositiveInt = 14
    volatility_ma_type: str = "EMA"
    volatility_ma_length: PositiveInt = 20
    trailing_stop_pct: PositiveFloat = 50.0
    take_profit_pct: PositiveFloat = 3000.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0085


class DualMomentumBreakthroughVolatilityFilterStrategy(Strategy):
    """Long-only hourly DEMA/EMA crossover strategy with daily volatility filtering.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed one-unit order maps to ``order_fraction``).
    The source 50% trailing stop and 3000% take profit are kept, but they are effectively
    inert as loss protection, so ``stop_loss_pct`` adds a loss exit from the actual average
    entry price on completed bars. Every full exit latches: cancel open orders and keep
    closing reduce-only until actually flat with nothing pending, with no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualMomentumBreakthroughVolatilityFilterStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source hourly timeframe")
        if config.volatility_ma_type not in {"EMA", "SMA"}:
            raise ValueError("volatility_ma_type must be EMA or SMA")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self.trailing_stop: float | None = None
        self.entry_price: float | None = None
        self._exit_pending = False

    def _new_signal_engine(self) -> SignalEngine:
        """Build a fresh source-compatible signal state machine."""
        return SignalEngine(
            self.config.dema_length,
            self.config.ema_length,
            self.config.atr_lookback,
            self.config.volatility_ma_type,
            self.config.volatility_ma_length,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        in_position = bool(self.portfolio.is_net_long(self.config.instrument_id))
        low = bar.low.as_double()
        if in_position and not self._exit_pending and self._stop_hit(low):
            self._exit_pending = True
        if self._exit_pending:
            self.trailing_stop = None
            self.entry_price = None
            if self._latch_exit(in_position):
                return
            in_position = False
        decision = decide_position_action(
            signal=signal,
            position_open=in_position,
            bar_open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=low,
            close=bar.close.as_double(),
            trailing_stop=self.trailing_stop,
            entry_price=self.entry_price,
            trailing_stop_pct=self.config.trailing_stop_pct,
            take_profit_pct=self.config.take_profit_pct,
        )
        self.trailing_stop = decision.trailing_stop
        self.entry_price = decision.entry_price
        if self._has_pending_orders():
            return
        if decision.action == "EXIT":
            self.trailing_stop = None
            self.entry_price = None
            self._latch_exit(True)
        elif decision.action == "ENTER":
            self._submit_entry(bar.close.as_double())

    def _stop_hit(self, low: float) -> bool:
        """Added loss exit from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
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
        return False

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update source indicators using the completed bar's UTC event time."""
        occurred_at = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        return self.signals.update(
            occurred_at,
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, price: float) -> None:
        """Submit one managed market buy for the source single-position lifecycle."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self.trailing_stop = None
        self.entry_price = None
        self._exit_pending = False
