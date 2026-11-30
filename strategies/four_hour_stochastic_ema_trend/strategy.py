from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "four-hour-stochastic-ema-trend"


def next_ema(previous: float | None, value: float, period: int) -> float:
    """Return the next EMA value, seeded with the first input value."""
    if period <= 0:
        raise ValueError("period must be positive")
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return the raw stochastic value for a complete high-low window."""
    if not highs or len(highs) != len(lows):
        return None
    highest = max(highs)
    lowest = min(lows)
    spread = highest - lowest
    if spread <= 0.0:
        return None
    return 100.0 * (close - lowest) / spread


def crossover(current_left: float, current_right: float, previous_left: float, previous_right: float) -> bool:
    """Match PineScript crossover semantics for two completed-bar series."""
    return current_left > current_right and previous_left <= previous_right


def crossunder(current_left: float, current_right: float, previous_left: float, previous_right: float) -> bool:
    """Match PineScript crossunder semantics for two completed-bar series."""
    return current_left < current_right and previous_left >= previous_right


def signal_action(
    *,
    current_k: float,
    current_d: float,
    previous_k: float,
    previous_d: float,
    current_fast: float,
    current_medium: float,
    current_slow: float,
    previous_fast: float,
    previous_medium: float,
    previous_slow: float,
) -> str | None:
    """Return the FMZ action when all three crossings occur on one bar."""
    buy = (
        crossover(current_k, current_d, previous_k, previous_d)
        and crossover(current_fast, current_slow, previous_fast, previous_slow)
        and crossover(current_medium, current_slow, previous_medium, previous_slow)
    )
    if buy:
        return "enter_long"
    sell = (
        crossunder(current_k, current_d, previous_k, previous_d)
        and crossunder(current_fast, current_slow, previous_fast, previous_slow)
        and crossunder(current_medium, current_slow, previous_medium, previous_slow)
    )
    if sell:
        return "exit_long"
    return None


class FourHourStochasticEmaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the four-hour stochastic and EMA trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 5
    ema_medium_period: PositiveInt = 15
    ema_slow_period: PositiveInt = 50
    stochastic_k_period: PositiveInt = 13
    stochastic_d_period: PositiveInt = 15
    stochastic_smooth_period: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6394
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class FourHourStochasticEmaTrend(Strategy):
    """Enter and exit a long position on simultaneous stochastic and EMA crossings.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1.0 BTC size maps to ``order_fraction``
    from the benchmark-window median close). The added ``stop_loss_pct`` loss exit (not in
    the source) is measured from the actual average entry price (``avg_px_open``) on
    completed bars, so it is rebuilt after a restart; a hit cancels open orders and latches
    reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: FourHourStochasticEmaTrendConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self._fast: float | None = None
        self._medium: float | None = None
        self._slow: float | None = None
        self._highs: deque[float] = deque(maxlen=config.stochastic_k_period)
        self._lows: deque[float] = deque(maxlen=config.stochastic_k_period)
        self._raw_stochastic: deque[float] = deque(maxlen=config.stochastic_smooth_period)
        self._smoothed_k: deque[float] = deque(maxlen=config.stochastic_d_period)
        self._previous_values: tuple[float, float, float, float, float] | None = None
        self._exit_pending = False

    def _validate_config(self) -> None:
        if not (
            self.config.ema_fast_period
            < self.config.ema_medium_period
            < self.config.ema_slow_period
        ):
            raise ValueError("EMA periods must be ordered from fast to slow")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required_bars = max(
            self.config.ema_slow_period,
            self.config.stochastic_k_period
            + self.config.stochastic_smooth_period
            + self.config.stochastic_d_period
            - 2,
        )
        required = self.config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            current = self._update_series(data)
            if current is not None:
                self._previous_values = current

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        current = self._update_series(bar)
        trade_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
        if self._exit_pending or (in_position and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(in_position):
                if current is not None:
                    self._previous_values = current
                return
        if current is None or self._previous_values is None or self._has_pending_orders():
            if current is not None:
                self._previous_values = current
            return

        current_k, current_d, current_fast, current_medium, current_slow = current
        previous_k, previous_d, previous_fast, previous_medium, previous_slow = self._previous_values
        action = signal_action(
            current_k=current_k,
            current_d=current_d,
            previous_k=previous_k,
            previous_d=previous_d,
            current_fast=current_fast,
            current_medium=current_medium,
            current_slow=current_slow,
            previous_fast=previous_fast,
            previous_medium=previous_medium,
            previous_slow=previous_slow,
        )
        self._previous_values = current
        if action == "enter_long" and not self.portfolio.is_net_long(self.config.instrument_id):
            self._enter_long(bar.close.as_double())
        elif action == "exit_long" and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _stop_hit(self, low: float) -> bool:
        """Percent stop below the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_long:
            # Net position without a long strategy record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _update_series(self, bar: Bar) -> tuple[float, float, float, float, float] | None:
        close = bar.close.as_double()
        self._fast = next_ema(self._fast, close, self.config.ema_fast_period)
        self._medium = next_ema(self._medium, close, self.config.ema_medium_period)
        self._slow = next_ema(self._slow, close, self.config.ema_slow_period)
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        if len(self._highs) < self.config.stochastic_k_period:
            return None
        raw = stochastic_value(close, tuple(self._highs), tuple(self._lows))
        if raw is None:
            return None
        self._raw_stochastic.append(raw)
        if len(self._raw_stochastic) < self.config.stochastic_smooth_period:
            return None
        current_k = sum(self._raw_stochastic) / len(self._raw_stochastic)
        self._smoothed_k.append(current_k)
        if len(self._smoothed_k) < self.config.stochastic_d_period:
            return None
        current_d = sum(self._smoothed_k) / len(self._smoothed_k)
        return current_k, current_d, self._fast, self._medium, self._slow

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._fast = None
        self._medium = None
        self._slow = None
        self._highs.clear()
        self._lows.clear()
        self._raw_stochastic.clear()
        self._smoothed_k.clear()
        self._previous_values = None
        self._exit_pending = False
