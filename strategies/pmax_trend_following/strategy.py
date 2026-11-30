from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _SimpleMovingAverage:
    """Maintain a fixed-size arithmetic mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        if len(self._values) < self.period:
            return None
        return self._sum / self.period

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _PineEma:
    """Calculate a Pine-style EMA initialized from the first source value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _PineAtr:
    """Calculate Pine ATR or the source alternative SMA of true range."""

    def __init__(self, period: int, use_wilder: bool) -> None:
        self.period = period
        self.use_wilder = use_wilder
        self.previous_close: float | None = None
        self._seed = _SimpleMovingAverage(period)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low if self.use_wilder else None
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if true_range is None:
            return self.value

        if self.value is None:
            self.value = self._seed.update(true_range)
        elif self.use_wilder:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        else:
            self.value = self._seed.update(true_range)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._seed.reset()
        self.value = None


class _PmaxSignalState:
    """Reproduce the source EMA, carried PMax bands, and crossover signals."""

    def __init__(
        self,
        moving_average_length: int,
        atr_period: int,
        atr_multiplier: float,
        change_atr: bool,
    ) -> None:
        self.moving_average = _PineEma(moving_average_length)
        self.atr = _PineAtr(atr_period, use_wilder=change_atr)
        self.atr_multiplier = atr_multiplier
        self.long_stop: float | None = None
        self.short_stop: float | None = None
        self.direction = 1
        self.previous_average: float | None = None
        self.previous_pmax: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, float | None]:
        """Return long signal, short signal, and current PMax for one closed bar."""
        source = (high + low) / 2.0
        average = self.moving_average.update(source)
        atr = self.atr.update(high, low, close)
        if average is None or atr is None:
            return False, False, None

        raw_long_stop = average - self.atr_multiplier * atr
        raw_short_stop = average + self.atr_multiplier * atr
        previous_long_stop = self.long_stop if self.long_stop is not None else raw_long_stop
        previous_short_stop = self.short_stop if self.short_stop is not None else raw_short_stop

        if average > previous_long_stop:
            self.long_stop = max(raw_long_stop, previous_long_stop)
        else:
            self.long_stop = raw_long_stop
        if average < previous_short_stop:
            self.short_stop = min(raw_short_stop, previous_short_stop)
        else:
            self.short_stop = raw_short_stop

        if self.direction == -1 and average > previous_short_stop:
            self.direction = 1
        elif self.direction == 1 and average < previous_long_stop:
            self.direction = -1

        pmax = self.long_stop if self.direction == 1 else self.short_stop
        crossed_up = (
            self.previous_average is not None
            and self.previous_pmax is not None
            and average > pmax
            and self.previous_average <= self.previous_pmax
        )
        crossed_down = (
            self.previous_average is not None
            and self.previous_pmax is not None
            and average < pmax
            and self.previous_average >= self.previous_pmax
        )
        self.previous_average = average
        self.previous_pmax = pmax
        return crossed_up, crossed_down, pmax

    def reset(self) -> None:
        self.moving_average.reset()
        self.atr.reset()
        self.long_stop = None
        self.short_stop = None
        self.direction = 1
        self.previous_average = None
        self.previous_pmax = None


STRATEGY_SLUG = "pmax-trend-following"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class PmaxTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    moving_average_length: PositiveInt = 10
    change_atr: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00076


class PmaxTrendFollowing(Strategy):
    """Reverse between long and short positions on source PMax crossovers.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The legacy fixed 1 HYPE order maps to ``order_fraction``
    0.000611 at leverage 1 (1 x median daily HYPEUSDT close 61.146 over the benchmark
    window / 100,000). An opposite cross closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: PmaxTrendFollowingConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals_state = _PmaxSignalState(
            moving_average_length=config.moving_average_length,
            atr_period=config.atr_period,
            atr_multiplier=config.atr_multiplier,
            change_atr=config.change_atr,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._signals(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _signals(self, bar: Bar) -> tuple[bool, bool]:
        long_signal, short_signal, _ = self._update(bar)
        return long_signal, short_signal

    def _update(self, bar: Bar) -> tuple[bool, bool, float | None]:
        return self._signals_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals_state.reset()
