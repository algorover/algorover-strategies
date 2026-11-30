from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-multi-timeframe-pivot-trend-breakthrough"

def crossed_over(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    """Return whether the first series crossed strictly above the second series."""
    return previous_a <= previous_b and current_a > current_b


def crossed_under(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    """Return whether the first series crossed strictly below the second series."""
    return previous_a >= previous_b and current_a < current_b


@dataclass(frozen=True)
class WeeklyPivot:
    """Completed-week pivot levels used by every bar in the following UTC week."""

    r3: float
    s3: float


class _WeeklyPivotTracker:
    """Aggregate daily bars and expose only the previous completed UTC week."""

    def __init__(self, factor: int) -> None:
        self._factor = factor
        self._week: tuple[int, int] | None = None
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self.pivot: WeeklyPivot | None = None

    def update(self, bar: Bar) -> WeeklyPivot | None:
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        iso = timestamp.isocalendar()
        week = (iso.year, iso.week)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if self._week is None:
            self._week = week
            self._high = high
            self._low = low
            self._close = close
            return None

        if week != self._week:
            pp = (self._high + self._low + self._close) / 3.0
            self.pivot = WeeklyPivot(
                r3=self._high + self._factor * (pp - self._low),
                s3=self._low - 2.0 * (self._high - pp),
            )
            self._week = week
            self._high = high
            self._low = low
            self._close = close
            return self.pivot

        self._high = max(self._high, high)
        self._low = min(self._low, low)
        self._close = close
        return self.pivot

    def reset(self) -> None:
        self._week = None
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self.pivot = None


def risk_exit_count(
    high: float,
    low: float,
    entry_price: float,
    stop_loss_pct: float,
    take_profit_pcts: tuple[float, float, float, float],
) -> tuple[bool, int]:
    """Return ``(stop_hit, reached_take_profit_legs)`` for a completed long bar.

    The stop compares scaled by 100 so an exact boundary touch is not lost to float error.
    """
    if low * 100.0 <= entry_price * (100.0 - stop_loss_pct):
        return True, 0
    reached = sum(high >= entry_price * (1.0 + pct / 100.0) for pct in take_profit_pcts)
    return False, reached


class DynamicMultiTimeframePivotTrendBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    factor: PositiveInt = 2
    rsi_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 15.0
    take_profit_1_pct: PositiveFloat = 3.0
    take_profit_2_pct: PositiveFloat = 5.0
    take_profit_3_pct: PositiveFloat = 7.0
    take_profit_4_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicMultiTimeframePivotTrendBreakthrough(Strategy):
    """Daily long-only RSI/EMA crossover strategy with previous-week pivots.

    The FMZ source permits long entries only. Its nominal short entry therefore acts
    as a long close when price crosses below S3. Four equal exit legs reproduce the
    3%, 5%, 7%, and 10% take-profit schedule, while every remaining leg shares the
    15% stop. Completed daily OHLC values drive protective exits in the bar engine.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (``order_fraction`` replaces the former
    balance-based ``notional_fraction``). Take-profit legs are reduce-only closes
    of the actual position quantity. The stop is measured from the actual average
    entry price; a breach, or a net long without a strategy position record,
    cancels open orders and closes reduce-only through a persistent latch until
    actually flat with nothing pending, with no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DynamicMultiTimeframePivotTrendBreakthroughConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        take_profits = self._take_profit_pcts(config)
        if tuple(sorted(take_profits)) != take_profits:
            raise ValueError("take-profit percentages must be ordered")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._weekly = _WeeklyPivotTracker(int(config.factor))
        self._ema_rsi: float | None = None
        self._previous_cc: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_pivot: WeeklyPivot | None = None
        self._entry_price: float | None = None
        self._completed_take_profit_legs = 0
        self._exit_pending = False

    @staticmethod
    def _take_profit_pcts(
        config: DynamicMultiTimeframePivotTrendBreakthroughConfig,
    ) -> tuple[float, float, float, float]:
        return (
            float(config.take_profit_1_pct),
            float(config.take_profit_2_pct),
            float(config.take_profit_3_pct),
            float(config.take_profit_4_pct),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        position = self._open_position()
        net_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = position is not None or net_long
        stop_hit = False
        reached_legs = 0
        if position is not None:
            # The loss exit always uses the actual average fill price.
            stop_hit, reached_legs = risk_exit_count(
                bar.high.as_double(),
                bar.low.as_double(),
                float(position.avg_px_open),
                float(self.config.stop_loss_pct),
                self._take_profit_pcts(self.config),
            )
        if self._exit_pending or stop_hit or (net_long and position is None):
            if self._latch_exit(in_position):
                return
            position = None
        if signals is None or self._has_pending():
            return

        if position is None:
            self._reset_position_state()
            if signals[0]:
                self._enter_long(bar.close.as_double())
            return

        if self._entry_price is None:
            self._entry_price = float(position.avg_px_open)
            self._completed_take_profit_legs = 0

        long_entry, pivot_exit, support_exit = signals
        if pivot_exit or support_exit:
            self._flatten()
            return

        if reached_legs > self._completed_take_profit_legs:
            remaining_legs = 4 - self._completed_take_profit_legs
            newly_reached = reached_legs - self._completed_take_profit_legs
            self._partial_close(newly_reached / remaining_legs)
            self._completed_take_profit_legs = reached_legs

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._reset_position_state()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        pivot = self._weekly.update(bar)
        self._rsi.update_raw(bar.close.as_double())
        if not self._rsi.initialized:
            return None

        rsi = float(self._rsi.value)
        alpha = 2.0 / (float(self.config.rsi_period) + 1.0)
        self._ema_rsi = rsi if self._ema_rsi is None else alpha * rsi + (1.0 - alpha) * self._ema_rsi
        cc = 3.0 * rsi - 2.0 * self._ema_rsi

        long_entry = False
        pivot_exit = False
        support_exit = False
        if trade and self._previous_cc is not None:
            long_entry = crossed_over(self._previous_cc, 0.0, cc, 0.0)
        if (
            trade
            and pivot is not None
            and self._previous_pivot is not None
            and self._previous_high is not None
            and self._previous_low is not None
        ):
            pivot_exit = crossed_over(
                self._previous_high,
                self._previous_pivot.r3,
                bar.high.as_double(),
                pivot.r3,
            )
            support_exit = crossed_under(
                self._previous_low,
                self._previous_pivot.s3,
                bar.low.as_double(),
                pivot.s3,
            )

        self._previous_cc = cc
        self._previous_high = bar.high.as_double()
        self._previous_low = bar.low.as_double()
        self._previous_pivot = pivot
        if not trade:
            return None
        return long_entry, pivot_exit, support_exit

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending(self) -> bool:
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
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _partial_close(self, fraction: float) -> None:
        position = self._open_position()
        if position is None:
            return
        if fraction >= 1.0:
            self._flatten()
            return
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(position.quantity) * fraction, round_down=True)
        except ValueError:
            return
        if quantity is None or float(quantity) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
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

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_position_state()

    def _reset_position_state(self) -> None:
        self._entry_price = None
        self._completed_take_profit_legs = 0

    def on_reset(self) -> None:
        self._exit_pending = False
        self._reset_position_state()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
