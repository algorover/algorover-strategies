# -*- coding: utf-8 -*-
"""BB Signals - Bollinger 3-sigma reversion with dual RSI gating.

Long when price pierces the lower 3-sigma band, short when it pierces the
upper one, but only while price sits inside a wide SMA/ATR channel and
neither the 1H nor the 4H RSI says the move has already gone too far.

Ported from a TradingView Pine v6 indicator. Three details of that original
are reproduced deliberately, because the obvious implementation gets each of
them wrong:

* The bands are built on the **close**, with a **population** standard
  deviation (Pine's ta.stdev defaults to biased=true). Nautilus'
  BollingerBands is built on the typical price (H+L+C)/3, so it is not used
  here - the bands are computed directly instead.
* ta.atr and ta.rsi are Wilder-smoothed. The Nautilus indicators advance
  their state on every update and cannot be read one step ahead, so the
  Wilder recursions live here, split into a committed state and a
  provisional read.
* The 4H RSI is evaluated against the *forming* 4H bar, folded up from the
  1H stream rather than subscribed separately, so one feed drives everything
  and no bar boundary can drift.

Everything is judged live
-------------------------
A closed bar commits indicator state. No decision waits for one.

Every trade tick extends the forming bar - running high, running low,
provisional close - and **recomputes every level from it**: both Bollinger
bands, the mid-band, the SMA/ATR channel, the 1H RSI, the 4H RSI and the ATR
that sets the stop distance. The entry test and the take-profit test read
those live values, so the bands breathe with price between bar closes,
exactly as they do on a chart.

Orders
------
Entries and take-profits are **market orders**, sent the instant the live
test passes. They pay the spread; that cost is real and is not modelled
away.

The stop is a resting stop-market at the venue, its trigger fixed from the
actual fill. Resting there makes it faster than any client-side check - it
fills on the print that reaches it, with no round trip.

If the stop cannot be established - the level is not computable, or the
venue rejects the order - the position is closed immediately rather than
carried unprotected. A market entry can fill well past the price that
triggered it, which is exactly when a stop is most likely to be refused for
sitting on the wrong side of the mark.

Only one position at a time, and none while an entry order is in flight.
After a stop, trading pauses for ``stop_cooldown_bars`` and then resumes as
soon as the entry conditions are met again.

Which mode runs is decided by the data, not by a setting. Ticks and bars
are both subscribed; a bar that saw at least one tick has already been
judged in real time and is not re-decided on its close. Without a tick feed
- a backtest, or a bar-only venue - the same tests run on the bar close
instead, so the package still produces a benchmark.

The channel ATR is not trusted until ``channel_atr_period`` x
``channel_warmup_multiple`` bars have closed. Wilder smoothing seeds after a
single period but reads roughly 40% high there, which widens Band B by half
and lets through entries the channel exists to block.
"""

from __future__ import annotations

from collections import deque
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.core.message import Event
from nautilus_trader.model.data import Bar, BarType, TradeTick
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.position import Position
from nautilus_trader.trading.strategy import Strategy


class BBSignalsConfig(ManagedStrategyConfig, frozen=True):
    """Parameters for :class:`BBSignals`.

    Defaults reproduce the published BTCUSDT perpetual 1H configuration.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    max_hold_bars: PositiveInt = 168

    # Band A - the entry trigger. Close-based, population stdev.
    band_period: PositiveInt = 20
    band_sigma: PositiveFloat = 3.0

    # Band B - where entries are allowed, as SMA +/- ATR * multiple.
    channel_period: PositiveInt = 100
    channel_atr_period: PositiveInt = 300
    channel_atr_mult: PositiveFloat = 5.0

    # RSI gates. The 1H figure blocks entries into an extreme move on this
    # timeframe; the 4H figure blocks entries against the higher one.
    rsi_period: PositiveInt = 14
    rsi_long_min: float = 25.0      # no long at or below this 1H RSI
    rsi_short_max: float = 75.0     # no short at or above this 1H RSI
    htf_hours: PositiveInt = 4
    htf_rsi_period: PositiveInt = 14
    htf_long_min: float = 30.0      # no long below this 4H RSI
    htf_short_max: float = 70.0     # no short above this 4H RSI

    # Exits.
    stop_atr_period: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 1.5

    # Bars to sit out after a stop, counted from the stopping bar itself.
    # Once it elapses the setup is taken again as soon as it is complete.
    stop_cooldown_bars: int = 1

    # Bars of history required before the channel ATR is trusted. Wilder
    # smoothing does not converge in one period: at 1x the ATR(300) reads
    # about 40% high, which widens Band B by half and lets through entries
    # the channel exists to block. Measured convergence is ~6% at 3x and
    # negligible by 7x.
    channel_warmup_multiple: PositiveInt = 7

    # Require the previous bar to have sat inside the band. The live bot
    # leaves this off: continuous evaluation plus "only when flat" already
    # stops a second entry while price rides the band.
    require_fresh_cross: bool = False

    enable_long: bool = True
    enable_short: bool = True


class _WilderState:
    """Wilder's running average as a committed value plus a look-ahead.

    ``commit`` advances the state on a finished observation; ``provisional``
    reads one step forward without touching it, which is what a forming bar
    needs.
    """

    def __init__(self, length: int) -> None:
        self._length = int(length)
        self.value: float | None = None
        self._seed: list[float] = []

    def commit(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self._length:
                self.value = sum(self._seed) / self._length
            return
        n = self._length
        self.value = (self.value * (n - 1) + value) / n

    def provisional(self, value: float) -> float | None:
        if self.value is None:
            return None
        n = self._length
        return (self.value * (n - 1) + value) / n


class _WilderRSI:
    """Wilder RSI on 0..100, readable against a forming bar."""

    def __init__(self, length: int) -> None:
        self._length = int(length)
        self._up = _WilderState(length)
        self._down = _WilderState(length)
        self.prev_close: float | None = None

    @property
    def ready(self) -> bool:
        return self._up.value is not None and self.prev_close is not None

    def commit(self, close: float) -> None:
        if self.prev_close is not None:
            change = close - self.prev_close
            self._up.commit(max(change, 0.0))
            self._down.commit(max(-change, 0.0))
        self.prev_close = close

    def provisional(self, close: float) -> float | None:
        if not self.ready:
            return None
        change = close - self.prev_close
        return self._read(self._up.provisional(max(change, 0.0)),
                          self._down.provisional(max(-change, 0.0)))

    def peek_after(self, closed: float, close: float) -> float | None:
        """What the RSI would read if ``closed`` were committed first.

        Needed when the forming higher-timeframe bar has opened a new bucket:
        the bucket that just ended has to be folded in before the provisional
        step, or the reading lags by one bucket.
        """
        if not self.ready:
            return None
        n = self._length
        change = closed - self.prev_close
        up = (self._up.value * (n - 1) + max(change, 0.0)) / n
        down = (self._down.value * (n - 1) + max(-change, 0.0)) / n
        change = close - closed
        return self._read((up * (n - 1) + max(change, 0.0)) / n,
                          (down * (n - 1) + max(-change, 0.0)) / n)

    @staticmethod
    def _read(up: float | None, down: float | None) -> float | None:
        if up is None or down is None:
            return None
        if down == 0.0:
            return 100.0
        if up == 0.0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + up / down))


class _WilderATR:
    """Wilder ATR, readable against a forming bar's running extremes."""

    def __init__(self, length: int) -> None:
        self._state = _WilderState(length)
        self._prev_close: float | None = None

    def _true_range(self, high: float, low: float) -> float:
        if self._prev_close is None:
            return high - low
        return max(high - low,
                   abs(high - self._prev_close),
                   abs(low - self._prev_close))

    def commit(self, high: float, low: float, close: float) -> None:
        self._state.commit(self._true_range(high, low))
        self._prev_close = close

    def provisional(self, high: float, low: float) -> float | None:
        return self._state.provisional(self._true_range(high, low))


class _HigherTimeframeRSI:
    """Wilder RSI on bars folded up from a faster stream.

    Reports the *forming* higher-timeframe bar, using the latest price as its
    provisional close - what a TradingView chart shows. Only closed buckets
    advance the smoothing state, so no future information is used, and only
    bars commit them, so a bar close is always the bucket's true close.
    """

    def __init__(self, period_ns: int, length: int) -> None:
        self._period_ns = int(period_ns)
        self._rsi = _WilderRSI(length)
        self._bucket: int | None = None
        self._bucket_close: float | None = None
        self._first_partial = True

    @property
    def ready(self) -> bool:
        return self._rsi.ready

    def commit(self, ts_event: int, close: float) -> None:
        bucket = int(ts_event) // self._period_ns
        if self._bucket is None:
            self._bucket = bucket
            # A stream starting mid-bucket has no true close for it.
            self._first_partial = (int(ts_event) % self._period_ns) != 0
        elif bucket != self._bucket:
            if self._first_partial:
                self._first_partial = False
                self._rsi.prev_close = self._bucket_close
            elif self._bucket_close is not None:
                self._rsi.commit(self._bucket_close)
            self._bucket = bucket
        self._bucket_close = close

    def provisional(self, ts_event: int, close: float) -> float | None:
        """Read the forming higher-timeframe bar.

        If this tick has already opened a new bucket, the one that just ended
        must be folded in first - otherwise the value lags a whole bucket.
        """
        if self._bucket is None:
            return None
        if (int(ts_event) // self._period_ns != self._bucket
                and not self._first_partial
                and self._bucket_close is not None):
            return self._rsi.peek_after(self._bucket_close, close)
        return self._rsi.provisional(close)


class BBSignals(Strategy):
    """Bollinger 3-sigma reversion, long and short, with RSI gating."""

    def __init__(self, config: BBSignalsConfig) -> None:
        super().__init__(config)
        self.instrument_id = config.instrument_id
        self.bar_type = config.bar_type
        self.instrument = None

        c = config
        # Closed bars only; the forming bar is added on top at read time.
        self._closes: deque[float] = deque(maxlen=max(c.band_period - 1, 1))
        self._channel_closes: deque[float] = deque(
            maxlen=max(c.channel_period - 1, 1))
        self._channel_atr = _WilderATR(c.channel_atr_period)
        self._stop_atr = _WilderATR(c.stop_atr_period)
        self._rsi = _WilderRSI(c.rsi_period)
        self._htf_rsi = _HigherTimeframeRSI(
            c.htf_hours * 3_600_000_000_000, c.htf_rsi_period)

        # The bar being built right now, tracked from ticks.
        self._forming_high: float | None = None
        self._forming_low: float | None = None
        self._forming_close: float | None = None
        self._forming_ts = 0

        self._bar_index = 0
        self._stopped_at_bar: int | None = None
        self._pierced_low = False
        self._pierced_high = False
        self._ticks_this_bar = 0

        self._entry_pending = False
        self._entry_order_id = None
        self._halt_entries = False
        self._stopping = False
        self._opened_at_bar = None
        self._exiting = False
        self._stop_order_id: ClientOrderId | None = None
        self._exit_order_id: ClientOrderId | None = None

    # -- lifecycle ----------------------------------------------------

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.instrument_id)
        if self.instrument is None:
            self.log.error(f"No instrument for {self.instrument_id}")
            self.stop()
            return
        # Bars advance the indicator state; ticks drive the decisions.
        # Both are always requested: whether ticks actually arrive is what
        # selects the mode, not a setting. A live venue streams them and the
        # strategy judges continuously; a backtest has none and it falls back
        # to the bar close, so one package behaves correctly in both.
        self.subscribe_bars(self.bar_type)
        self.subscribe_trade_ticks(self.instrument_id)

    def on_stop(self) -> None:
        self._halt_entries = True
        self._stopping = True
        self.cancel_all_orders(self.instrument_id)
        self.close_all_positions(self.instrument_id)

    def on_reset(self) -> None:
        c = self.config
        self._closes.clear()
        self._channel_closes.clear()
        self._channel_atr = _WilderATR(c.channel_atr_period)
        self._stop_atr = _WilderATR(c.stop_atr_period)
        self._rsi = _WilderRSI(c.rsi_period)
        self._htf_rsi = _HigherTimeframeRSI(
            c.htf_hours * 3_600_000_000_000, c.htf_rsi_period)
        self._forming_high = self._forming_low = self._forming_close = None
        self._forming_ts = 0
        self._bar_index = 0
        self._stopped_at_bar = None
        self._pierced_low = self._pierced_high = False
        self._ticks_this_bar = 0
        self._entry_order_id = None
        self._halt_entries = False
        self._stopping = False
        self._opened_at_bar = None
        self._entry_pending = False
        self._exiting = False
        self._stop_order_id = None
        self._exit_order_id = None

    # -- data ---------------------------------------------------------

    def on_bar(self, bar: Bar) -> None:
        """Fold the closed bar into every indicator and start a fresh one."""
        if bar.bar_type != self.bar_type or self.instrument is None:
            return
        high, low, close = float(bar.high), float(bar.low), float(bar.close)
        self._bar_index += 1

        # Whether this bar pierced can only be known once it has closed, so
        # it is recorded against the bands as they stood at that moment.
        levels = self._levels(high, low, close, bar.ts_event)
        pierced_low = levels is not None and low < levels["lower"]
        pierced_high = levels is not None and high > levels["upper"]

        self._channel_atr.commit(high, low, close)
        self._stop_atr.commit(high, low, close)
        self._rsi.commit(close)
        self._htf_rsi.commit(bar.ts_event, close)
        self._closes.append(close)
        self._channel_closes.append(close)

        self._forming_high = self._forming_low = self._forming_close = None

        ticks_seen = self._ticks_this_bar
        self._ticks_this_bar = 0
        if ticks_seen:
            self._pierced_low, self._pierced_high = pierced_low, pierced_high
            # A tick feed is running and has already judged this bar in real
            # time, at the prices it actually traded through. Re-deciding on
            # the close would only add a stale second opinion.
            return

        # No tick feed, so the bar is all there is. A tick feed would have
        # seen price reach the band somewhere inside the bar, so the extremes
        # stand in for it - testing the close alone would miss almost every
        # excursion, since a close beyond a 3-sigma band is far rarer than a
        # touch. Filters and the take-profit still read the close, which is
        # the only price a bar can be acted on at.
        self._forming_ts = bar.ts_event
        if levels is not None:
            self._decide(close, levels, low_probe=low, high_probe=high)
        # Fresh-cross reads the previous completed bar, not the current excursion.
        self._pierced_low, self._pierced_high = pierced_low, pierced_high

    def on_trade_tick(self, tick: TradeTick) -> None:
        """Every trade re-runs the rule set. This is the decision point."""
        if tick.instrument_id != self.instrument_id or self.instrument is None:
            return
        self._ticks_this_bar += 1
        price = float(tick.price)
        self._forming_high = (price if self._forming_high is None
                              else max(self._forming_high, price))
        self._forming_low = (price if self._forming_low is None
                             else min(self._forming_low, price))
        self._forming_close = price
        self._forming_ts = tick.ts_event

        levels = self._levels(self._forming_high, self._forming_low,
                              price, tick.ts_event)
        if levels is not None:
            self._decide(price, levels)

    def _decide(self, price: float, levels: dict[str, float], *,
                low_probe: float | None = None,
                high_probe: float | None = None) -> None:
        """Take profit if in a position, otherwise consider an entry.

        ``low_probe`` and ``high_probe`` are the prices tested against the
        bands. On a tick they are the tick itself; on a bar they are its
        extremes.
        """
        position = self._open_position()
        if position is not None:
            self._check_target(position, levels["middle"], price)
        elif not self._entry_pending and not self._halt_entries:
            self._consider_entry(
                price, levels,
                low_probe=price if low_probe is None else low_probe,
                high_probe=price if high_probe is None else high_probe,
            )

    # -- indicator reads ----------------------------------------------

    def _levels(self, high: float, low: float, close: float,
                ts_event: int) -> dict[str, float] | None:
        """Band values as they read right now, forming bar included.

        None until every input has warmed up.
        """
        c = self.config
        if len(self._closes) < c.band_period - 1:
            return None
        if len(self._channel_closes) < c.channel_period - 1:
            return None
        # Wilder smoothing seeds after one period but is nowhere near its
        # value there. Trading on that ATR gives Band B the wrong width for
        # thousands of bars, so nothing is judged until it has converged.
        if self._bar_index < c.channel_atr_period * c.channel_warmup_multiple:
            return None

        channel_atr = self._channel_atr.provisional(high, low)
        stop_atr = self._stop_atr.provisional(high, low)
        rsi = self._rsi.provisional(close)
        htf_rsi = self._htf_rsi.provisional(ts_event, close)
        if channel_atr is None or stop_atr is None:
            return None
        if rsi is None or htf_rsi is None:
            return None

        window = list(self._closes) + [close]
        middle = sum(window) / len(window)
        # Population stdev - Pine's ta.stdev is biased by default. The sample
        # formula widens every band and shifts the breakout prices.
        variance = sum((v - middle) ** 2 for v in window) / len(window)
        offset = c.band_sigma * (variance ** 0.5)

        channel_window = list(self._channel_closes) + [close]
        channel_mid = sum(channel_window) / len(channel_window)
        channel_offset = channel_atr * c.channel_atr_mult

        return {
            "middle": middle,
            "upper": middle + offset,
            "lower": middle - offset,
            "channel_upper": channel_mid + channel_offset,
            "channel_lower": channel_mid - channel_offset,
            "stop_distance": stop_atr * c.stop_atr_mult,
            "rsi": rsi,
            "htf_rsi": htf_rsi,
        }

    # -- decisions ----------------------------------------------------

    def _open_position(self) -> Position | None:
        positions = self.cache.positions_open(
            instrument_id=self.instrument_id, strategy_id=self.id)
        return positions[0] if positions else None

    def _cooling_down(self) -> bool:
        if self.config.stop_cooldown_bars <= 0 or self._stopped_at_bar is None:
            return False
        elapsed = self._bar_index - self._stopped_at_bar
        return elapsed <= self.config.stop_cooldown_bars

    def _consider_entry(self, price: float, levels: dict[str, float], *,
                        low_probe: float, high_probe: float) -> None:
        c = self.config
        if self._halt_entries or self._entry_pending or self._open_position() is not None:
            return
        if any(not order.is_reduce_only for order in self.cache.orders_open(
                instrument_id=self.instrument_id, strategy_id=self.id)):
            return
        if self._cooling_down():
            return
        # Band B holds entries to the middle of the range; outside it the
        # move is treated as a trend rather than something to fade.
        if not levels["channel_lower"] <= price <= levels["channel_upper"]:
            return

        wants_long = c.enable_long and low_probe < levels["lower"]
        wants_short = c.enable_short and high_probe > levels["upper"]
        if wants_long == wants_short:       # neither, or somehow both
            return
        if c.require_fresh_cross:
            if wants_long and self._pierced_low:
                return
            if wants_short and self._pierced_high:
                return

        rsi, htf = levels["rsi"], levels["htf_rsi"]
        if wants_long and (rsi <= c.rsi_long_min or htf < c.htf_long_min):
            return
        if wants_short and (rsi >= c.rsi_short_max or htf > c.htf_short_max):
            return

        # Market, so the fill lands where the condition turned true.
        quantity = self._entry_quantity(price)
        if quantity is None:
            return
        self._entry_pending = True
        self._submit_market(
            OrderSide.BUY if wants_long else OrderSide.SELL,
            quantity,
            reduce_only=False,
        )

    def _entry_quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.instrument_id], fallback_price=price,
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
                strategy_slug="bb-signals-btc", instrument_id=str(self.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-signals-btc", instrument_id=str(self.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _check_target(self, position: Position, middle: float,
                      price: float) -> None:
        """Close at market the moment price reaches the live mid-band."""
        if self._exiting:
            # A close order is already in flight; ticks keep arriving.
            return
        reached = price >= middle if position.is_long else price <= middle
        timed_out = (self._opened_at_bar is not None and
                     self._bar_index - self._opened_at_bar >= self.config.max_hold_bars)
        if not reached and not timed_out:
            return
        # The stop stays where it is until the position is actually gone.
        # Cancelling first and then having the close rejected would leave the
        # position with neither a stop nor an exit, which is the one state
        # this strategy must never reach. Both orders are reduce-only, so if
        # the stop fills first the close is refused rather than reversing.
        self._exiting = True
        self._submit_market(
            OrderSide.SELL if position.is_long else OrderSide.BUY,
            position.quantity,
            reduce_only=True,
            position_id=position.id,
            track_as_exit=True,
        )

    def _submit_market(self, side: OrderSide, quantity, *, reduce_only: bool,
                       position_id=None, track_as_exit: bool = False) -> None:
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=side,
            quantity=quantity,
            time_in_force=TimeInForce.GTC,
            reduce_only=reduce_only,
        )
        if not reduce_only:
            self._entry_order_id = order.client_order_id
        if track_as_exit:
            self._exit_order_id = order.client_order_id
        if position_id is not None:
            self.submit_order(order, position_id=position_id)
        else:
            self.submit_order(order)

    # -- protection ---------------------------------------------------

    def _place_stop(self, position: Position, stop_price: float) -> None:
        """Rest the stop at the venue; its trigger is fixed at the fill."""
        if not isfinite(stop_price) or stop_price <= 0:
            self._abandon_unprotected("invalid stop level")
            return
        trigger = self.instrument.make_price(stop_price)
        entry = float(position.avg_px_open)
        if (float(trigger) >= entry if position.is_long else float(trigger) <= entry):
            self._abandon_unprotected("stop rounded across entry")
            return
        stop = self.order_factory.stop_market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.SELL if position.is_long else OrderSide.BUY,
            quantity=position.quantity,
            trigger_price=trigger,
            time_in_force=TimeInForce.GTC,
            reduce_only=True,
        )
        self._stop_order_id = stop.client_order_id
        self.submit_order(stop, position_id=position.id)

    def _cancel_stop(self) -> None:
        if self._stop_order_id is None:
            return
        order = self.cache.order(self._stop_order_id)
        self._stop_order_id = None
        if order is not None and not order.is_closed:
            self.cancel_order(order)

    def _abandon_unprotected(self, reason: str) -> None:
        """Close out rather than hold a position with no stop behind it."""
        self._halt_entries = True
        if self._stopping:
            return
        self._cancel_entry_remainder()
        position = self._open_position()
        if position is None or self._exiting:
            return
        self.log.error(f"No stop in place ({reason}); closing the position")
        self._stop_order_id = None
        self._exiting = True
        self._submit_market(
            OrderSide.SELL if position.is_long else OrderSide.BUY,
            position.quantity,
            reduce_only=True,
            position_id=position.id,
            track_as_exit=True,
        )

    # -- events -------------------------------------------------------

    def on_position_opened(self, event: Event) -> None:
        """Pin the stop to the fill, then rest it."""
        self._opened_at_bar = self._bar_index
        self._cancel_entry_remainder()
        position = self.cache.position(event.position_id)
        if position is None:
            return
        entry = float(position.avg_px_open)
        high = self._forming_high if self._forming_high is not None else entry
        low = self._forming_low if self._forming_low is not None else entry
        close = self._forming_close if self._forming_close is not None else entry
        levels = self._levels(high, low, close, self._forming_ts)
        if levels is None:
            # Nothing to size a stop from. Do not carry the position.
            self._abandon_unprotected("stop distance unavailable")
            return
        distance = levels["stop_distance"]
        stop_price = (entry - distance if position.is_long
                      else entry + distance)
        self._place_stop(position, stop_price)
        self.log.info(
            f"{'LONG' if position.is_long else 'SHORT'} {entry:.2f} "
            f"stop {stop_price:.2f} target {levels['middle']:.2f}",
        )

    def _cancel_entry_remainder(self) -> None:
        if self._entry_order_id is None:
            return
        order = self.cache.order(self._entry_order_id)
        if order is not None and not order.is_closed:
            self.cancel_order(order)

    def on_position_changed(self, event: Event) -> None:
        """Keep protective quantity aligned with partial entry/exit fills."""
        position = self.cache.position(event.position_id)
        if position is None or self._stop_order_id is None:
            return
        stop = self.cache.order(self._stop_order_id)
        if stop is not None and not stop.is_closed:
            # ModifyOrder quantity is total order size, not remaining leaves.
            quantity = self.instrument.make_qty(float(position.quantity) + float(stop.filled_qty))
            if stop.quantity != quantity:
                self.modify_order(stop, quantity=quantity)

    def on_position_closed(self, event: Event) -> None:
        """A stop fill starts the cooldown; a target fill does not."""
        stop_id = self._stop_order_id
        if stop_id is not None:
            order = self.cache.order(stop_id)
            if order is not None and order.filled_qty > 0:
                self._stopped_at_bar = self._bar_index
        self._cancel_entry_remainder()
        self._cancel_stop()
        self._opened_at_bar = None
        self._exit_order_id = None
        self._entry_pending = False
        self._exiting = False

    def _order_failed(self, event: Event) -> None:
        """An entry that never opened, a stop refused, or a close refused."""
        client_order_id = getattr(event, "client_order_id", None)
        if client_order_id is not None and client_order_id == self._stop_order_id:
            # The venue refused the stop. A market entry can fill well past
            # its trigger price, which puts the stop on the wrong side of the
            # mark and gets it rejected - exactly when it is needed most.
            self._abandon_unprotected("venue rejected the stop")
            return
        if client_order_id is not None and client_order_id == self._exit_order_id:
            # Do not build a strategy-local retry policy. Runtime owns recovery;
            # retain any resting stop and block further exposure.
            self._halt_entries = True
            self._cancel_entry_remainder()
            self.log.error("Exit refused; new entries halted, Runtime reconciliation required")
            return
        if client_order_id == self._entry_order_id:
            self._entry_pending = False
            self._entry_order_id = None
            self._halt_entries = True

    def on_order_canceled(self, event: Event) -> None:
        if event.client_order_id == self._entry_order_id:
            self._entry_pending = False
            self._entry_order_id = None
        elif event.client_order_id == self._stop_order_id:
            self._abandon_unprotected("protective stop canceled")

    def on_order_expired(self, event: Event) -> None:
        self.on_order_canceled(event)

    def on_order_modify_rejected(self, event: Event) -> None:
        """A rejected amendment does not reject the existing protective order."""
        if event.client_order_id != self._stop_order_id:
            return
        position = self._open_position()
        if position is None:
            return
        stop = self.cache.order(self._stop_order_id)
        if stop is not None and not stop.is_closed and stop.leaves_qty >= position.quantity:
            self.log.warning("Stop amendment refused; existing stop still covers the position")
            return
        self._abandon_unprotected("stop amendment refused without sufficient existing protection")

    def on_order_denied(self, event: Event) -> None:
        self._order_failed(event)

    def on_order_rejected(self, event: Event) -> None:
        self._order_failed(event)
