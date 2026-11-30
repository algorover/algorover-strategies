"""Completed closes reenter rolling standard-deviation bands after an excursion; a passive limit fades the recovered extreme, with entry-ATR risk and holding exits."""
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import ceil

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, OrderSizingErrorCode, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ar-mr-bollinger-reentry"
# Venues that cap a reduce-only order at the open position (Lighter testnet, 2026-11-11):
# a residual below the minimum is sent at the minimum and only the residual fills.
OVERSIZE_REDUCE_ONLY_VENUES = frozenset({"LIGHTER"})
# Headroom so a minimum-notional exit sized at one price still clears it after a small move.
OVERSIZE_NOTIONAL_HEADROOM = 1.05


def plan_exit_quantity(*, quantity, price, venue, size_increment, multiplier=1.0, min_quantity=None, min_notional=None):
    """Reduce-only exit size for an actual position: ``(quantity, None)`` or ``(None, error)``.

    The same minimum checks the Nautilus RiskEngine applies decide whether the residual can
    be sent. Below them, capped venues get an oversized order; elsewhere the residual is
    unclosable and resending it would only be denied again.
    """
    try:
        validate_order_minimums(quantity=quantity, price=price, contract_multiplier=multiplier,
                                min_quantity=min_quantity, min_notional=min_notional)
        return quantity, None
    except OrderSizingError as error:
        if error.code != OrderSizingErrorCode.BELOW_MINIMUM or venue not in OVERSIZE_REDUCE_ONLY_VENUES:
            return None, error
    floor = max(quantity, min_quantity or 0.0,
                (min_notional or 0.0)*OVERSIZE_NOTIONAL_HEADROOM/(price*multiplier))
    return ceil(floor/size_increment-1e-9)*size_increment, None


class SignalState:
    """Completed-close standard-deviation band reentry, with causal ATR risk."""
    def __init__(self, lookback, atr_length):
        self.lookback, self.atr_length = lookback, atr_length
        self.closes = deque(maxlen=lookback)
        self.atr = self.previous_close = self.previous_deviation = None

    def advance(self, high, low, close, volume=0.0):
        tr = high-low if self.previous_close is None else max(high-low, abs(high-self.previous_close), abs(low-self.previous_close))
        self.previous_close = close
        self.atr = tr if self.atr is None else self.atr+(tr-self.atr)/self.atr_length
        self.closes.append(close)
        if len(self.closes) < self.lookback:
            return None
        mean = sum(self.closes)/len(self.closes)
        scale = (sum((v-mean)**2 for v in self.closes)/len(self.closes))**0.5
        current = (close-mean)/max(scale,close*1e-9)
        previous, self.previous_deviation = self.previous_deviation, current
        return previous, current, self.atr

def excursion_fade_direction(previous: float | None, current: float, threshold: float) -> int:
    """A genuine market-state crossing, never a scheduled reopening."""
    if previous is None:
        return 0
    if previous < -threshold <= current:
        return 1
    if previous > threshold >= current:
        return -1
    return 0


def exit_required(*, close, entry, entry_atr, side, stop_atr, min_stop_bps, hold, limit,
                  take_profit_atr=0.0):
    if entry <= 0 or entry_atr <= 0:
        return True
    distance = max(entry_atr*stop_atr, entry*min_stop_bps/10000.0)
    move = side*(close-entry)
    return (move <= -distance or hold >= limit
            or (take_profit_atr > 0 and move >= entry_atr*take_profit_atr))


def side_exit_parameters(config, side):
    return (config.stop_atr, config.max_hold_bars) if side > 0 else (config.short_stop_atr, config.short_max_hold_bars)


def trend_alignment(direction, close, mean, delta, slope_only=False, short_price_filter=False):
    """Causal slow-EMA trend; optionally allow a pullback below its slow centre."""
    effective_slope_only = slope_only and not (direction < 0 and short_price_filter)
    return mean is not None and direction*delta > 0 and (effective_slope_only or direction*(close-mean) > 0)


class ArMrBollingerReentryConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "3-MINUTE-LAST-INTERNAL"
    lookback: PositiveInt = 12
    atr_length: PositiveInt = 14
    deviation_atr: PositiveFloat = 0.7
    stop_atr: PositiveFloat = 5.0
    short_stop_atr: PositiveFloat = 5.0
    take_profit_atr: PositiveFloat = 1.5
    min_stop_bps: PositiveFloat = 20.0
    max_hold_bars: PositiveInt = 20
    short_max_hold_bars: PositiveInt = 16
    entry_offset_bps: PositiveFloat = 2.0
    exit_offset_bps: PositiveFloat = 2.0
    entry_ttl_bars: PositiveInt = 1
    mean_exit: bool = False
    resting_target: bool = True
    allow_long: bool = True
    allow_short: bool = True
    trend_filter: bool = False
    trend_length: PositiveInt = 120
    trend_slope_bars: PositiveInt = 1
    slope_only: bool = False
    short_price_filter: bool = False
    maker_time_exit: bool = False
    exit_grace_bars: PositiveInt = 3
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 1.0


class ArMrBollingerReentry(Strategy):
    """Completed market episodes rest post-only limits; actual-fill ATR exits.

    Candle replay does not establish queue priority or guaranteed maker fills.
    """
    def __init__(self, config: ArMrBollingerReentryConfig):
        super().__init__(config)
        if config.leverage < 1 or config.order_fraction > 1 or not (config.allow_long or config.allow_short):
            raise ValueError("invalid managed sizing or directions")
        self.instrument = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.instrument_id != config.instrument_id:
            raise ValueError("bar_type must match instrument_id")
        if requested.spec.price_type != config.bar_type.spec.price_type:
            raise ValueError("signal and input price types must match")
        if requested.spec.timedelta < config.bar_type.spec.timedelta:
            raise ValueError("cannot derive finer signals from coarser input")
        if requested.spec.timedelta % config.bar_type.spec.timedelta:
            raise ValueError("signal interval must be an integer multiple of input")
        if requested.spec.timedelta > config.bar_type.spec.timedelta and not requested.is_internally_aggregated():
            raise ValueError("coarser signals must use INTERNAL aggregation")
        if max(config.entry_offset_bps, config.exit_offset_bps) >= 10000:
            raise ValueError("limit offsets must be below 10000")
        self.signal_bar_type = config.bar_type if requested.spec.timedelta == config.bar_type.spec.timedelta else requested
        self.composite_bar_type = None
        if self.signal_bar_type != config.bar_type:
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(f"{self.signal_bar_type}@{source_prefix}-{source_origin}")
        self.indicators = SignalState(config.lookback, config.atr_length)
        self._trend_mean = None
        self._trend_delta = 0.0
        self._trend_history = deque(maxlen=config.trend_slope_bars+1)
        self._soft_exit_started = False
        self._soft_exit_age = 0
        if timedelta(days=config.warmup_days) < self.signal_bar_type.spec.timedelta * max(config.lookback, config.atr_length):
            raise ValueError("warmup_days is shorter than the indicator horizon")
        self._exit_pending = False
        self._opening_pending = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_age = 0
        self._last_bar_ns = None
        self._cancel_retry = False
        self._last_close = None
        self._unclosable_exit = None

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now()-timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            # Native aggregation otherwise emits a partial first interval when
            # starting mid-window, including an initial single source minute.
            params = {"skip_first_non_full_bar": True}
            self.request_aggregated_bars([self.composite_bar_type], start=start, params=params)
            self.subscribe_bars(self.composite_bar_type, params=params)

    def _advance(self, bar):
        close = bar.close.as_double()
        self._last_close = close
        previous_mean = self._trend_mean
        self._trend_mean = close if previous_mean is None else previous_mean+2.0/(self.config.trend_length+1)*(close-previous_mean)
        self._trend_history.append(self._trend_mean)
        self._trend_delta = self._trend_mean-self._trend_history[0]
        return self.indicators.advance(bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.volume.as_double())

    def on_historical_data(self, data):
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def _pending(self):
        return self._opening_pending or self._working_orders()

    def _working_orders(self):
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _positions(self):
        return self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)

    def _exit_quantity(self, position):
        """Reduce-only quantity for the actual position, or None for an unclosable residual.

        The residual is re-evaluated on every call, so a changed position, price or
        instrument rule resumes the exit; only the rejection event is reported once.
        """
        instrument = self.instrument
        actual = float(position.quantity)
        min_quantity = float(instrument.min_quantity) if instrument.min_quantity is not None else None
        min_notional = float(instrument.min_notional) if instrument.min_notional is not None else None
        quantity, error = plan_exit_quantity(
            quantity=float(instrument.make_qty(actual, round_down=True)),
            price=self._last_close or float(position.avg_px_open),
            venue=self.config.instrument_id.venue.value, size_increment=float(instrument.size_increment),
            multiplier=float(instrument.multiplier), min_quantity=min_quantity, min_notional=min_notional)
        if error is None:
            self._unclosable_exit = None
            return instrument.make_qty(quantity)
        key = (actual, min_quantity, min_notional)
        if self._unclosable_exit != key:
            self._unclosable_exit = key
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                                        error=error, context={"reduce_only": True, "position_quantity": actual})
        return None

    def _close_positions(self):
        position = self._positions()[0]
        quantity = self._exit_quantity(position)
        if quantity is None:
            return
        if quantity == position.quantity:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        # No position_id: the RiskEngine would deny an order larger than the position.
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if position.is_long else OrderSide.BUY,
            quantity=quantity, reduce_only=True))

    def _close(self):
        first_request = not self._exit_pending
        self._exit_pending = True
        if getattr(self, "_draining_exit", False):
            return
        self._draining_exit = True
        try:
            if (first_request or getattr(self, "_cancel_retry", False)) and self._working_orders():
                self._cancel_retry = False
                self.cancel_all_orders(self.config.instrument_id)
            if self._working_orders():
                return
            if self._positions():
                self._close_positions()
            elif not self._pending():
                self._exit_pending = False
        finally:
            self._draining_exit = False

    def on_bar(self, bar):
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        timestamp = getattr(bar, "ts_event", None)
        if timestamp is not None:
            previous_timestamp = getattr(self, "_last_bar_ns", None)
            interval_ns = int(self.signal_bar_type.spec.timedelta.total_seconds()*1_000_000_000)
            self._last_bar_ns = timestamp
            if previous_timestamp is not None and (timestamp <= previous_timestamp or timestamp-previous_timestamp > 2*interval_ns):
                # A broken completed-bar stream is not a fresh entry signal.
                self._faulted = True
                self._close()
                return
        values = self._advance(bar)
        if self._exit_pending:
            self._close()
            return
        positions = self._positions()
        if self._opening_pending:
            self._entry_age += 1
            if self._entry_age >= self.config.entry_ttl_bars:
                self.cancel_all_orders(self.config.instrument_id)
        if positions and (self._entry_atr <= 0 or float(positions[0].avg_px_open) <= 0):
            # Restart/reset protection must not wait for indicator warmup.
            self._faulted = True
            self._close()
            return
        if values is None:
            if positions:
                self._faulted = True
                self._close()
            return
        previous, current, atr = values
        close = bar.close.as_double()
        if positions:
            self._hold += 1
            entry = float(positions[0].avg_px_open)
            side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
            stop_atr, hold_limit = side_exit_parameters(self.config, side)
            if exit_required(
                close=close, entry=entry, entry_atr=self._entry_atr, side=side,
                stop_atr=stop_atr, min_stop_bps=self.config.min_stop_bps,
                hold=0, limit=hold_limit, take_profit_atr=0.0,
            ):
                self._close()
            elif (self._soft_exit_started or self._hold >= hold_limit
                  or (self.config.mean_exit and side*current >= 0)
                  or (not self.config.resting_target and side*(close-entry) >= self._entry_atr*self.config.take_profit_atr)):
                if self.config.maker_time_exit:
                    self._passive_close(side, close)
                else:
                    self._close()
            elif self.config.resting_target and not self._working_orders():
                target = self.instrument.make_price(entry+side*self._entry_atr*self.config.take_profit_atr)
                quantity = self._exit_quantity(positions[0])
                if side*(close-float(target)) >= 0 or quantity is None:
                    self._close()
                else:
                    self.submit_order(self.order_factory.limit(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.SELL if side > 0 else OrderSide.BUY,
                        quantity=quantity, price=target, post_only=True, reduce_only=True))
            return
        if self._faulted or self._pending():
            return
        direction = excursion_fade_direction(previous, current, self.config.deviation_atr)
        if self.config.trend_filter and not trend_alignment(direction, close, self._trend_mean, self._trend_delta, self.config.slope_only, self.config.short_price_filter):
            return
        if (direction == 1 and self.config.allow_long) or (direction == -1 and self.config.allow_short):
            self._enter(direction, close, atr)

    def _passive_close(self, side, close):
        """Bounded non-risk close attempt; completed-bar loss stops remain immediate."""
        if not self._soft_exit_started:
            self._soft_exit_started = True
            self._soft_exit_age = 0
            if self._working_orders():
                self.cancel_all_orders(self.config.instrument_id)
        else:
            self._soft_exit_age += 1
        if self._soft_exit_age >= self.config.exit_grace_bars:
            self._close()
            return
        if self._working_orders() or not self._positions():
            return
        quantity = self._exit_quantity(self._positions()[0])
        if quantity is None:
            self._close()
            return
        price = self.instrument.make_price(close*(1+side*self.config.exit_offset_bps/10000))
        self.submit_order(self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if side > 0 else OrderSide.BUY,
            quantity=quantity, price=price, post_only=True, reduce_only=True))

    def _enter(self, direction, price, atr):
        if self._pending() or self._positions() or self._faulted:
            return
        limit_price = self.instrument.make_price(price*(1-direction*self.config.entry_offset_bps/10000))
        price = float(limit_price)
        try:
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price)
            c = self.config
            decision = capital_fraction_decision(initial_capital=c.initial_capital, leverage=c.leverage, order_fraction=c.order_fraction, max_total_exposure_fraction=c.max_total_exposure_fraction, max_equivalent_leverage=c.max_equivalent_leverage, current_equity=snapshot.current_equity, current_gross_exposure=snapshot.current_gross_exposure, reserved_open_order_exposure=snapshot.reserved_open_order_exposure, price=price, contract_multiplier=float(self.instrument.multiplier))
            qty = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=float(qty), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=float(self.instrument.min_quantity) if self.instrument.min_quantity is not None else None, min_notional=float(self.instrument.min_notional) if self.instrument.min_notional is not None else None)
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error)
            return
        emit_order_sizing_approved(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), context={"target_notional":decision.target_notional, "current_equity":snapshot.current_equity, "current_gross_exposure":snapshot.current_gross_exposure, "reserved_open_order_exposure":snapshot.reserved_open_order_exposure, "maximum_notional":decision.maximum_notional, "actual_notional":minimums.actual_notional, "quantity":float(qty)})
        self._opening_pending = True
        self._entry_age = 0
        self._entry_atr = atr
        self._hold = 0
        self._soft_exit_started = False
        self._soft_exit_age = 0
        self.submit_order(self.order_factory.limit(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL, quantity=qty, price=limit_price, post_only=True))

    def on_order_filled(self, event):
        if not self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) and not self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            self._opening_pending = False
        if self._exit_pending or self._faulted:
            self._close()

    def on_order_rejected(self, event):
        # A rejected close remains latched and is retried on the next bar.
        # Entry post-only rejection is an expected no-fill, not an opening.
        self._opening_pending = False

    def on_order_denied(self, event):
        self._opening_pending = False
        self._faulted = True

    def on_order_canceled(self, event):
        self._opening_pending = False
        if self._exit_pending or self._faulted:
            self._close()

    def on_order_cancel_rejected(self, event):
        # Do not abandon a stopped position behind an uncancelled profit order.
        self._faulted = True
        if self._exit_pending:
            self._cancel_retry = True

    def on_order_expired(self, event):
        self._opening_pending = False
        self._faulted = True

    def on_position_closed(self, event):
        self._entry_atr = 0.0
        self._hold = 0
        self._soft_exit_started = False
        self._soft_exit_age = 0
        if not self._positions() and not self._pending():
            self._exit_pending = False

    def on_stop(self):
        self._faulted = True
        self._close()
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self):
        self.indicators = SignalState(self.config.lookback, self.config.atr_length)
        self._trend_mean = None
        self._trend_delta = 0.0
        self._trend_history = deque(maxlen=self.config.trend_slope_bars+1)
        self._soft_exit_started = False
        self._soft_exit_age = 0
        self._exit_pending = self._opening_pending = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_age = 0
        self._last_bar_ns = None
        self._cancel_retry = False
        self._last_close = None
        self._unclosable_exit = None

