"""Trades a completed-bar rejection beyond a prior high-low range."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from zoneinfo import ZoneInfo

from algorover_backtest_core.exposure_gate import account_exposure_snapshot, mark_price, reserved_opening_orders, runtime_number
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, OrderSizingErrorCode, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from .signals import SignalState

STRATEGY_SLUG = "nr-20261125-range-reclaim"




def passive_entry_price(instrument, price, direction, offset_bps):
    """Keep a rounded entry at least one instrument tick on the passive side."""
    tick = runtime_number(instrument.price_increment)
    if (direction not in (-1, 1) or not math.isfinite(price) or price <= 0
            or not math.isfinite(tick) or tick <= 0
            or not math.isfinite(offset_bps) or offset_bps <= 0):
        raise OrderSizingError(OrderSizingErrorCode.INVALID_PRICE, "invalid passive entry inputs")
    raw = price - direction * max(price * offset_bps / 10000, tick)
    if not math.isfinite(raw) or raw <= 0:
        raise OrderSizingError(OrderSizingErrorCode.INVALID_PRICE, "no positive passive entry price")
    result = instrument.make_price(raw)
    if direction * (price - float(result)) <= 0:
        raise OrderSizingError(OrderSizingErrorCode.INVALID_PRICE, "rounded entry is not passive")
    return result


def entry_direction(previous, current):
    """Only a fresh market-derived crossing can select direction."""
    if previous is None:
        return 0
    if previous <= 0 < current:
        return 1
    return -1 if previous >= 0 > current else 0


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


class SignalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "3-MINUTE-LAST-INTERNAL"
    lookback: PositiveInt = 12
    trend_length: PositiveInt = 48
    trend_filter: bool = False
    session_start_hour: float = 0.0
    session_end_hour: float = 24.0
    session_timezone: str = "UTC"
    weekdays_only: bool = False
    atr_length: PositiveInt = 14
    stop_atr: PositiveFloat = 5.0
    short_stop_atr: PositiveFloat = 5.0
    take_profit_atr: PositiveFloat = 1.5
    min_stop_bps: PositiveFloat = 20.0
    max_hold_bars: PositiveInt = 20
    short_max_hold_bars: PositiveInt = 16
    entry_offset_bps: PositiveFloat = 2.0
    entry_ttl_bars: PositiveInt = 1
    resting_target: bool = True
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 1.0


class SignalStrategy(Strategy):
    """Use completed-bar signals, post-only entries and actual-fill ATR exits."""
    def __init__(self, config: SignalConfig):
        super().__init__(config)
        if config.leverage < 1 or config.order_fraction > 1 or not (config.allow_long or config.allow_short):
            raise ValueError("invalid managed sizing or directions")
        if not 0 <= config.session_start_hour < config.session_end_hour <= 24:
            raise ValueError("entry session must be a nonempty intraday interval within [0, 24]")
        self.session_timezone = ZoneInfo(config.session_timezone)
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
        if config.entry_offset_bps >= 10000:
            raise ValueError("entry_offset_bps must be below 10000")
        self.signal_bar_type = config.bar_type if requested.spec.timedelta == config.bar_type.spec.timedelta else requested
        self.composite_bar_type = None
        if self.signal_bar_type != config.bar_type:
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(f"{self.signal_bar_type}@{source_prefix}-{source_origin}")
        self.indicators = SignalState(config.lookback, config.atr_length, config.trend_length)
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

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None or self.instrument.is_inverse:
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
            self.subscribe_bars(self.config.bar_type)

    def _advance(self, bar):
        return self.indicators.advance(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())

    def on_historical_data(self, data):
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def _pending(self):
        return self._opening_pending or self._working_orders()

    def _working_orders(self):
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _positions(self):
        return self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)

    def _close(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True
        try:
            first_request = not self._exit_pending
            self._exit_pending = True
            working = list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
            working += list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
            # An unresolved market reduction already owns the drain.
            if any(getattr(order, "is_reduce_only", False) and getattr(order, "order_type", None) == OrderType.MARKET for order in working):
                return
            if (first_request or getattr(self, "_cancel_retry", False)) and self._working_orders():
                self._cancel_retry = False
                self.cancel_all_orders(self.config.instrument_id)
            if self._working_orders():
                return
            if self._positions():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        finally:
            self._closing = False

    def _check_position_exit(self, close, position):
        entry = float(position.avg_px_open)
        if self._entry_atr <= 0 or entry <= 0:
            self._faulted = True
            self._close()
            return True
        side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
        stop_atr, hold_limit = side_exit_parameters(self.config, side)
        if exit_required(
            close=close, entry=entry, entry_atr=self._entry_atr, side=side,
            stop_atr=stop_atr, min_stop_bps=self.config.min_stop_bps,
            hold=self._hold, limit=hold_limit,
            take_profit_atr=0.0 if self.config.resting_target else self.config.take_profit_atr,
        ):
            self._close()
            return True
        return False

    def on_bar(self, bar):
        if (bar.bar_type == self.config.bar_type and bar.bar_type != self.signal_bar_type
                and self.instrument is not None):
            if self._exit_pending:
                self._close()
            else:
                positions = self._positions()
                if positions:
                    self._check_position_exit(bar.close.as_double(), positions[0])
            return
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
            return
        previous, current, atr = values
        close = bar.close.as_double()
        if positions:
            self._hold += 1
            entry = float(positions[0].avg_px_open)
            side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
            if self._check_position_exit(close, positions[0]):
                return
            if self.config.resting_target and not self._working_orders():
                target = self.instrument.make_price(entry+side*self._entry_atr*self.config.take_profit_atr)
                if side*(close-float(target)) >= 0:
                    self._close()
                else:
                    self.submit_order(self.order_factory.limit(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.SELL if side > 0 else OrderSide.BUY,
                        quantity=self.instrument.make_qty(float(positions[0].quantity), round_down=True),
                        price=target, post_only=True, reduce_only=True))
            return
        if self._faulted or self._pending():
            return
        if not self._entry_session_open(bar.ts_event):
            return
        direction = entry_direction(previous, current)
        if self.config.trend_filter and (self.indicators.trend is None or (direction > 0 and close <= self.indicators.trend) or (direction < 0 and close >= self.indicators.trend)):
            return
        if (direction == 1 and self.config.allow_long) or (direction == -1 and self.config.allow_short):
            self._enter(direction, close, atr)

    def _entry_session_open(self, timestamp_ns):
        local = datetime.fromtimestamp(timestamp_ns/1_000_000_000, timezone.utc).astimezone(self.session_timezone)
        hour = local.hour+local.minute/60+local.second/3600
        return ((not self.config.weekdays_only or local.weekday() < 5)
                and self.config.session_start_hour <= hour < self.config.session_end_hour)

    def _enter(self, direction, price, atr):
        if self._pending() or self._positions() or self._faulted:
            return
        try:
            limit_price = passive_entry_price(self.instrument, price, direction, self.config.entry_offset_bps)
            price = float(limit_price)
            target = self.config.instrument_id
            same_account_markets = [target]
            for position in self.cache.positions_open():
                other = position.instrument_id
                if other.venue == target.venue and other not in same_account_markets:
                    mark_price(self.cache, other)
                    same_account_markets.append(other)
            for order in reserved_opening_orders(self.cache):
                other = order.instrument_id
                if other == self.config.instrument_id:
                    continue
                instrument = self.cache.instrument(other)
                try:
                    multiplier = runtime_number(instrument.multiplier) if instrument is not None else 0
                except (AttributeError, TypeError, ValueError):
                    multiplier = 0
                if not math.isfinite(multiplier) or multiplier <= 0:
                    raise OrderSizingError(OrderSizingErrorCode.INVALID_EXPOSURE_LIMIT, "reserved instrument metadata is unavailable")
                raw_price = getattr(order, "price", None)
                try:
                    order_price = runtime_number(raw_price) if raw_price is not None else 0
                except (TypeError, ValueError):
                    order_price = 0
                if not math.isfinite(order_price) or order_price <= 0:
                    mark_price(self.cache, other)
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, same_account_markets, fallback_price=price)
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
        self.submit_order(self.order_factory.limit(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL, quantity=qty, price=limit_price, post_only=True))

    def on_order_filled(self, event):
        client_id = getattr(event, "client_order_id", None)
        if client_id is None or self.cache.order(client_id) is None:
            self._faulted = True
            self._close()
            return
        if not self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) and not self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            self._opening_pending = False
        if self._exit_pending:
            self._close()

    def on_order_rejected(self, event):
        # A rejected close remains latched and is retried on the next bar.
        # Entry post-only rejection is an expected no-fill, not an opening.
        self._opening_pending = False
        client_id = getattr(event, "client_order_id", None)
        order = self.cache.order(client_id) if client_id is not None else None
        if client_id is None or order is None or order.is_reduce_only:
            self._faulted = True
            self._exit_pending = True
            self._cancel_retry = True
            self._close()

    def on_order_denied(self, event):
        self._opening_pending = False
        self._faulted = True
        self._cancel_retry = True
        self._close()

    def on_order_canceled(self, event):
        self._opening_pending = False
        if self._exit_pending:
            self._close()

    def on_order_cancel_rejected(self, event):
        client_id = getattr(event, "client_order_id", None)
        order = self.cache.order(client_id) if client_id is not None else None
        if order is not None and order.is_closed:
            self._opening_pending = bool(self._working_orders())
            if self._exit_pending:
                self._close()
            return
        # Do not abandon a stopped position behind an uncancelled profit order.
        self._faulted = True
        self._cancel_retry = True
        self._close()

    def on_order_expired(self, event):
        self._opening_pending = False
        self._faulted = True
        self._cancel_retry = True
        self._close()

    def on_position_opened(self, event):
        if self._exit_pending:
            self._close()

    def on_position_changed(self, event):
        if self._exit_pending:
            self._close()

    def on_position_closed(self, event):
        self._entry_atr = 0.0
        self._hold = 0
        if not self._positions() and not self._pending():
            self._exit_pending = False

    def on_stop(self):
        self._faulted = True
        self._close()
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)
        if self.composite_bar_type is not None:
            self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self):
        self.indicators = SignalState(self.config.lookback, self.config.atr_length, self.config.trend_length)
        self._exit_pending = self._opening_pending = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_age = 0
        self._last_bar_ns = None
        self._cancel_retry = False
