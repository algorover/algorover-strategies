from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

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


class _ExponentialMovingAverage:
    """Calculate a Pine-compatible EMA seeded by the first close."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None
        self.count = 0

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self._alpha * value + (1.0 - self._alpha) * self.value
        self.count += 1
        return self.value

    @property
    def initialized(self) -> bool:
        return self.count >= self.period

    def reset(self) -> None:
        self.value = None
        self.count = 0


class _ParabolicSar:
    """Calculate Parabolic SAR with Pine start, increment, and cap inputs."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start

        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


@dataclass(frozen=True)
class _BarDecision:
    """Describe entry and SAR exits calculated from one completed bar."""

    entry_side: OrderSide | None
    exit_long: bool
    exit_short: bool


STRATEGY_SLUG = "ema-parabolic-sar-combination"


class EmaParabolicSarCombinationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_period: PositiveInt = 8
    ema_long_period: PositiveInt = 21
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    fixed_stop_ticks: PositiveInt = 83
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


def _bar_decision(
    previous_short: float,
    previous_long: float,
    current_short: float,
    current_long: float,
    close: float,
    sar: float,
) -> _BarDecision:
    """Return entry direction and independent long or short exit flags."""

    crossed_up = previous_short <= previous_long and current_short > current_long
    crossed_down = previous_short >= previous_long and current_short < current_long
    entry_side = None
    if crossed_up and close > sar:
        entry_side = OrderSide.BUY
    elif crossed_down and close < sar:
        entry_side = OrderSide.SELL
    return _BarDecision(
        entry_side=entry_side,
        exit_long=close < sar,
        exit_short=close > sar,
    )


def _is_after_daily_cutoff(ts_event: int, hour: int = 15, minute: int = 15) -> bool:
    """Return whether a UTC bar event is at or after the daily cutoff."""

    event_time = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
    return (event_time.hour, event_time.minute) >= (hour, minute)


def _protective_stop_trigger(close: float, tick_size: float, ticks: int, net_position: float) -> float:
    """Return the close-relative stop trigger for the current net side."""

    if net_position == 0.0:
        raise ValueError("net_position must be non-zero")
    distance = ticks * tick_size
    return close - distance if net_position > 0.0 else close + distance


class EmaParabolicSarCombination(Strategy):
    """Trade EMA crosses confirmed by price location relative to Parabolic SAR.

    The strategy processes completed one-hour bars. Opposite EMA crosses reverse
    the net position, SAR crossings close the affected side, and a protective
    stop is refreshed 83 instrument ticks from each completed close. Positions
    are not retained after the source's 15:15 UTC daily cutoff.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the source fixed 1-unit size).
    An opposite cross no longer submits one netting order of target plus the open size:
    it cancels the protective stop, closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The resting
    tick stop is re-anchored to every close, so it is kept but is not a loss bound; the
    added ``stop_loss_pct`` loss exit (not in the source) is measured from the actual
    average entry price (``avg_px_open``) on completed bars, so it is rebuilt after a
    restart. A hit cancels open orders and latches reduce-only closing until flat with
    nothing pending. All exits, including the protective stop, are reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit, exit latch, reduce-only exits and shutdown close.
    """

    def __init__(self, config: EmaParabolicSarCombinationConfig) -> None:
        super().__init__(config)
        if config.ema_short_period >= config.ema_long_period:
            raise ValueError("ema_short_period must be less than ema_long_period")
        if config.sar_start > config.sar_maximum:
            raise ValueError("sar_start must not exceed sar_maximum")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = _ExponentialMovingAverage(int(config.ema_short_period))
        self._long_ema = _ExponentialMovingAverage(int(config.ema_long_period))
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._previous_emas: tuple[float, float] | None = None
        self._protective_stop = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        decision = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        net_position = float(self.portfolio.net_position(trade_id))
        in_position = net_position != 0.0
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=net_position > 0.0,
        )
        if self._exit_pending or stop_hit:
            self._protective_stop = None
            if self._latch_exit(in_position):
                return
            net_position = 0.0
            in_position = False
        if decision is None:
            return
        if _is_after_daily_cutoff(bar.ts_event):
            self._cancel_protective_stop()
            if in_position:
                self.close_all_positions(trade_id, reduce_only=True)
            return

        close = bar.close.as_double()
        if decision.entry_side is not None:
            is_same_side = (decision.entry_side == OrderSide.BUY and net_position > 0.0) or (
                decision.entry_side == OrderSide.SELL and net_position < 0.0
            )
            if not is_same_side:
                self._cancel_protective_stop()
                if in_position:
                    # Close the opposite position first; open only once actually flat.
                    self._deferred_entry = (decision.entry_side, close)
                    self.close_all_positions(trade_id, reduce_only=True)
                elif not self._has_pending():
                    self._enter(decision.entry_side, close)
                return
        if (decision.exit_long and net_position > 0.0) or (decision.exit_short and net_position < 0.0):
            self._cancel_protective_stop()
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._refresh_protective_stop(close, net_position)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _advance(self, bar: Bar) -> _BarDecision | None:
        close = bar.close.as_double()
        previous = self._previous_emas
        short_ema = self._short_ema.update(close)
        long_ema = self._long_ema.update(close)
        sar = self._sar.update(bar.high.as_double(), bar.low.as_double(), close)
        self._previous_emas = (short_ema, long_ema)
        if not self._long_ema.initialized or previous is None or sar is None:
            return None
        return _bar_decision(previous[0], previous[1], short_ema, long_ema, close, sar)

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

    def _refresh_protective_stop(self, close: float, net_position: float) -> None:
        assert self.instrument is not None
        self._cancel_protective_stop()
        if net_position == 0.0:
            return
        side = OrderSide.SELL if net_position > 0.0 else OrderSide.BUY
        trigger = _protective_stop_trigger(
            close,
            self.instrument.price_increment.as_double(),
            int(self.config.fixed_stop_ticks),
            net_position,
        )
        self._protective_stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=self.instrument.make_qty(abs(net_position)),
            trigger_price=self.instrument.make_price(trigger),
            reduce_only=True,
        )
        self.submit_order(self._protective_stop)

    def _cancel_protective_stop(self) -> None:
        if self._protective_stop is not None and not self._protective_stop.is_closed:
            self.cancel_order(self._protective_stop)
        self._protective_stop = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._protective_stop = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._sar.reset()
        self._previous_emas = None
        self._protective_stop = None
        self._exit_pending = False
        self._deferred_entry = None
