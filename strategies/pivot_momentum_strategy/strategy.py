from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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


STRATEGY_SLUG = "pivot-momentum-strategy"


@dataclass(frozen=True)
class _HourlyValues:
    """OHLC values returned for one completed hourly bar."""

    high: float
    low: float
    close: float


@dataclass(frozen=True)
class _MomentumValues:
    """Daily momentum values and crossover state returned after an update."""

    k: float
    d: float
    roc: float
    crossed_up: bool
    crossed_down: bool


@dataclass(frozen=True)
class _EvaluationValues:
    """Signal inputs returned when a UTC daily bar completes."""

    close: float
    pivot: float
    momentum: _MomentumValues


class _DailyMomentum:
    """Calculate Pine-compatible daily RSI, stochastic RSI, and ROC values."""

    def __init__(
        self,
        smooth_k: int,
        smooth_d: int,
        rsi_length: int,
        stochastic_length: int,
        roc_length: int,
    ) -> None:
        self.smooth_k = smooth_k
        self.smooth_d = smooth_d
        self.rsi_length = rsi_length
        self.stochastic_length = stochastic_length
        self.roc_length = roc_length
        self._closes: deque[float] = deque(maxlen=roc_length + 1)
        self._rsi_values: deque[float] = deque(maxlen=stochastic_length)
        self._raw_stochastic: deque[float] = deque(maxlen=smooth_k)
        self._k_values: deque[float] = deque(maxlen=smooth_d)
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous_k: float | None = None
        self._previous_d: float | None = None

    def update(self, close: float) -> _MomentumValues | None:
        """Update one daily close and return aligned momentum values when ready."""
        self._closes.append(close)
        roc = self._roc()
        rsi = self._rsi(close)
        self._previous_close = close
        if rsi is None:
            return None
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.stochastic_length:
            return None
        highest = max(self._rsi_values)
        lowest = min(self._rsi_values)
        if highest <= lowest:
            return None
        raw_stochastic = 100.0 * (rsi - lowest) / (highest - lowest)
        self._raw_stochastic.append(raw_stochastic)
        if len(self._raw_stochastic) < self.smooth_k:
            return None
        k = sum(self._raw_stochastic) / self.smooth_k
        self._k_values.append(k)
        if len(self._k_values) < self.smooth_d or roc is None:
            return None
        d = sum(self._k_values) / self.smooth_d
        crossed_up = (
            self._previous_k is not None
            and self._previous_d is not None
            and self._previous_k <= self._previous_d
            and k > d
        )
        crossed_down = (
            self._previous_k is not None
            and self._previous_d is not None
            and self._previous_k >= self._previous_d
            and k < d
        )
        self._previous_k = k
        self._previous_d = d
        return _MomentumValues(k, d, roc, crossed_up, crossed_down)

    def _roc(self) -> float | None:
        if len(self._closes) < self.roc_length + 1:
            return None
        previous = self._closes[0]
        if previous == 0.0:
            return None
        return 100.0 * (self._closes[-1] - previous) / previous

    def _rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            return None
        change = close - self._previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.rsi_length:
                return None
            self._average_gain = sum(self._seed_gains) / self.rsi_length
            self._average_loss = sum(self._seed_losses) / self.rsi_length
        else:
            weight = self.rsi_length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.rsi_length
            self._average_loss = (self._average_loss * weight + loss) / self.rsi_length
        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        ratio = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + ratio)


class _HourlyDrivenSignals:
    """Recreate the daily chart calculations from completed hourly bars."""

    def __init__(
        self,
        smooth_k: int,
        smooth_d: int,
        rsi_length: int,
        stochastic_length: int,
        roc_length: int,
    ) -> None:
        self._momentum = _DailyMomentum(
            smooth_k,
            smooth_d,
            rsi_length,
            stochastic_length,
            roc_length,
        )
        self._day_start: datetime | None = None
        self._day_end: datetime | None = None
        self._daily_close: float | None = None
        self._last_hour: _HourlyValues | None = None

    def update(
        self,
        timestamp: datetime,
        high: float,
        low: float,
        close: float,
    ) -> _EvaluationValues | None:
        """Return source signal inputs only when the UTC daily bar completes."""
        previous_hour = self._last_hour
        self._last_hour = _HourlyValues(high, low, close)
        adjusted = timestamp - timedelta(microseconds=1)
        day_start = adjusted.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        if self._day_start != day_start:
            self._day_start = day_start
            self._day_end = day_end
        self._daily_close = close
        if self._day_end is None or timestamp < self._day_end:
            return None
        momentum = self._momentum.update(self._daily_close)
        self._day_start = None
        self._day_end = None
        self._daily_close = None
        if momentum is None or previous_hour is None:
            return None
        pivot = (previous_hour.high + previous_hour.low + previous_hour.close) / 3.0
        return _EvaluationValues(close, pivot, momentum)


class PivotMomentumStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the pivot and momentum reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 14
    stochastic_length: PositiveInt = 14
    roc_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.001


class PivotMomentumStrategy(Strategy):
    """Port of the FMZ daily pivot and momentum reversal strategy.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the legacy fixed
    1-unit quantity and its doubled reversal order). A signal against an open position
    closes reduce-only first; the new side opens only in ``on_position_closed`` once flat
    with nothing pending. The source only reverses, so ``stop_loss_pct`` closes when a
    completed hourly bar breaches that distance from the actual average entry (also after
    a restart); a net position without a strategy position record is closed. Risk exits
    latch until flat with nothing pending.
    """

    def __init__(self, config: PivotMomentumStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _HourlyDrivenSignals(
            config.smooth_k,
            config.smooth_d,
            config.rsi_length,
            config.stochastic_length,
            config.roc_length,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        values = self._update(bar)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
        if values is None or self._has_pending():
            return
        side = self._entry_side(values)
        if side is not None:
            self._apply_entry(side, bar.close.as_double())

    def _update(self, bar: Bar) -> _EvaluationValues | None:
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return self._signals.update(
            timestamp,
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    @staticmethod
    def _entry_side(values: _EvaluationValues) -> OrderSide | None:
        """Return the source entry direction for one daily evaluation."""
        if (
            values.close > values.pivot
            and values.momentum.crossed_up
            and values.momentum.roc > 0.0
        ):
            return OrderSide.BUY
        if (
            values.close < values.pivot
            and values.momentum.crossed_down
            and values.momentum.roc < 0.0
        ):
            return OrderSide.SELL
        return None

    def _apply_entry(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        already_same_side = (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        )
        if already_same_side:
            return
        if is_long or is_short:
            # Close first; the new side opens only once the account is flat.
            self._flip(side, price)
        else:
            self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the open position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
