"""Adaptive ATR-band and fresh pullback signals with managed Runtime orders."""
from __future__ import annotations

from collections import deque
from datetime import timedelta
from decimal import Decimal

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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "eth-adaptive-atr-pullback"


class PostFlatPullbackState:
    """A new flat-only retrace, then a separate completed-close recovery."""
    def __init__(self, retrace, recovery):
        self.retrace, self.recovery = retrace, recovery
        self.reset()

    def reset(self):
        self.direction = self.phase = 0
        self.extreme = self.trough = self.atr = 0.0

    def advance(self, close, direction, atr):
        if not direction or atr <= 0:
            self.reset()
            return 0
        if direction != self.direction:
            self.direction, self.phase = direction, 0
            self.extreme, self.atr = close, atr
            return 0
        if not self.phase:
            self.extreme = max(self.extreme, close) if direction > 0 else min(self.extreme, close)
            if direction*(self.extreme-close) >= self.retrace*self.atr:
                self.phase, self.trough = 1, close
            return 0
        self.trough = min(self.trough, close) if direction > 0 else max(self.trough, close)
        if direction*(close-self.trough) >= self.recovery*self.atr:
            self.reset()
            return direction
        return 0


class AtrBandFlipState:
    """Wilder-ATR Supertrend bands, retaining only causal prior band state."""
    def __init__(self, atr_length, factor, adaptive_er=False, er_length=20, er_threshold=.3):
        self.length,self.factor=atr_length,factor
        self.trs=deque(maxlen=atr_length)
        self.atr=self.previous_close=None
        self.upper=self.lower=self.line=None
        self.stance=0
        self.adaptive_er,self.er_threshold=adaptive_er,er_threshold
        self.closes=deque(maxlen=er_length+1)
        self.changes=deque(maxlen=er_length)
        self.efficiency_ratio=None
        self.entry_stance=0

    def advance(self, high, low, close, volume):
        previous=self.previous_close
        self.closes.append(close)
        if previous is not None:
            self.changes.append(abs(close-previous))
        if len(self.changes)==self.changes.maxlen:
            self.efficiency_ratio=abs(close-self.closes[0])/max(sum(self.changes),1e-12)
        tr=high-low if previous is None else max(high-low,abs(high-previous),abs(low-previous))
        self.previous_close=close
        if self.atr is None:
            self.trs.append(tr)
            if len(self.trs)<self.length:
                return None
            self.atr=sum(self.trs)/self.length
        else:
            self.atr=(self.atr*(self.length-1)+tr)/self.length
        upper=(high+low)/2+self.factor*self.atr
        lower=(high+low)/2-self.factor*self.atr
        old_upper,old_lower,old_line=self.upper,self.lower,self.line
        prior_stance=self.stance
        if old_upper is not None and old_lower is not None:
            if not (lower>old_lower or previous<old_lower):
                lower=old_lower
            if not (upper<old_upper or previous>old_upper):
                upper=old_upper
        if old_upper is None:
            self.stance=-1
        elif old_line==old_upper:
            self.stance=1 if close>upper else -1
        else:
            self.stance=-1 if close<lower else 1
        self.upper,self.lower=upper,lower
        self.line=lower if self.stance>0 else upper
        direction=self.stance if prior_stance and self.stance!=prior_stance else 0
        self.entry_stance=self.stance
        if self.adaptive_er:
            if self.efficiency_ratio is None:
                return None
            if self.efficiency_ratio<self.er_threshold:
                self.entry_stance=-self.stance
                direction=-direction
        return 0,direction,self.atr


def make_oscillator_state(config):
    return AtrBandFlipState(config.atr_length, config.extension_atr,
                            config.adaptive_er, config.er_length, config.er_threshold)


def fresh_extension_direction(previous, current):
    return current


def exit_required(*, close, entry, entry_atr, side, stop_atr, min_stop_bps, hold, limit):
    if entry <= 0 or entry_atr <= 0:
        return True
    distance = max(entry_atr*stop_atr, entry*min_stop_bps/10000.0)
    move = side*(close-entry)
    return move <= -distance or hold >= limit


def side_exit_parameters(config, side):
    return (config.stop_atr, config.max_hold_bars) if side > 0 else (config.short_stop_atr, config.short_max_hold_bars)


class IntradayRegimeMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    atr_length: PositiveInt = 30
    extension_atr: PositiveFloat = 2.4
    stop_atr: PositiveFloat = 5.0
    short_stop_atr: PositiveFloat = 5.0
    min_stop_bps: PositiveFloat = 20.0
    max_hold_bars: PositiveInt = 16
    short_max_hold_bars: PositiveInt = 16
    limit_entry_atr: float = 0.01
    entry_post_only: bool = False
    entry_expiry_bars: PositiveInt = 1
    protective_stop: bool = True
    signal_exit: bool = True
    trail_atr: float = 2.0
    trail_activation_atr: float = 2.0
    adaptive_er: bool = True
    er_length: PositiveInt = 20
    er_threshold: PositiveFloat = .15
    pullback_enabled: bool = True
    pullback_retrace_atr: PositiveFloat = 1.25
    pullback_recovery_atr: PositiveFloat = 1.0
    pullback_bar_minutes: PositiveInt = 5
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 1.0


class IntradayRegimeMomentum(Strategy):
    """Adaptive ATR-band flips and independent, flat-only pullback recoveries."""
    def __init__(self, config: IntradayRegimeMomentumConfig):
        super().__init__(config)
        if config.leverage < 1 or config.order_fraction > 1 or not (config.allow_long or config.allow_short):
            raise ValueError("invalid managed sizing or directions")
        self.instrument = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if requested.spec.timedelta < config.bar_type.spec.timedelta:
            raise ValueError("cannot derive finer signals from coarser input")
        self.signal_bar_type = config.bar_type if requested.spec.timedelta == config.bar_type.spec.timedelta else requested
        self.composite_bar_type = None
        if self.signal_bar_type != config.bar_type:
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(f"{self.signal_bar_type}@{source_prefix}-{source_origin}")
        self.indicators = make_oscillator_state(config)
        if timedelta(days=config.warmup_days) < self.signal_bar_type.spec.timedelta * max(config.atr_length, config.er_length):
            raise ValueError("warmup_days is shorter than the indicator horizon")
        self._exit_pending = False
        self._opening_pending = False
        self._entry_atr = 0.0
        self._entry_hold_limit = 0
        self._hold = 0
        self._faulted = False
        self._entry_wait = 0
        self._stop_order_id = None
        self._best_close = None
        self._reversal_direction = 0
        self.pullback_bar_type = self.pullback_composite_type = None
        if config.pullback_enabled:
            interval = timedelta(minutes=config.pullback_bar_minutes)
            if interval < config.bar_type.spec.timedelta or interval >= self.signal_bar_type.spec.timedelta or self.signal_bar_type.spec.timedelta % interval:
                raise ValueError('pullback requires finer supported bars and ATR-band primary signals')
            secondary = BarType.from_str(f'{config.instrument_id}-{config.pullback_bar_minutes}-MINUTE-LAST-INTERNAL')
            self.pullback_bar_type = config.bar_type if interval == config.bar_type.spec.timedelta else secondary
            if self.pullback_bar_type != config.bar_type:
                source_spec = str(config.bar_type).removeprefix(f'{config.instrument_id}-')
                source_prefix, _, source_origin = source_spec.rsplit('-', 2)
                self.pullback_composite_type = BarType.from_str(f'{secondary}@{source_prefix}-{source_origin}')
        self._pullback = PostFlatPullbackState(config.pullback_retrace_atr, config.pullback_recovery_atr)
        self._pullback_flat_after = self._last_primary_ts = self._last_secondary_ts = 0
        self._last_primary_direction = 0
        self._deferred_secondary = None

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
        if self.pullback_bar_type is not None:
            if self.pullback_composite_type is None:
                self.subscribe_bars(self.pullback_bar_type)
            else:
                self.subscribe_bars(self.pullback_composite_type, params={"skip_first_non_full_bar": True})

    def _advance(self, bar):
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

    def _close(self):
        first_request = not self._exit_pending
        self._exit_pending = True
        if first_request and self._working_orders():
            self.cancel_all_orders(self.config.instrument_id)
        if self._working_orders():
            return
        if self._positions():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._pending():
            self._exit_pending = False

    def _reset_pullback(self, timestamp=0):
        if getattr(self.config, 'pullback_enabled', False):
            self._pullback.reset()
            self._pullback_flat_after = max(self._pullback_flat_after, timestamp)

    def on_bar(self, bar):
        if not getattr(self.config, 'pullback_enabled', False):
            return IntradayRegimeMomentum._on_signal_bar(self, bar)
        if bar.bar_type == self.signal_bar_type:
            self._last_primary_ts = bar.ts_event
            self._last_primary_direction = 0
            IntradayRegimeMomentum._on_signal_bar(self, bar)
            pending = self._deferred_secondary
            if pending is not None and pending.ts_event == bar.ts_event:
                self._deferred_secondary = None
                self._on_pullback_bar(pending)
        elif bar.bar_type == self.pullback_bar_type:
            primary_ns = int(self.signal_bar_type.spec.timedelta.total_seconds()*1e9)
            if bar.ts_event % primary_ns == 0 and self._last_primary_ts != bar.ts_event:
                self._deferred_secondary = bar
            else:
                if self._deferred_secondary is not None:
                    self._deferred_secondary = None
                    self._reset_pullback(bar.ts_event)
                    if self._last_primary_ts:
                        self._faulted = True
                        if self._positions():
                            self._close()
                        return
                self._on_pullback_bar(bar)

    def _on_pullback_bar(self, bar):
        if bar.ts_event <= self._last_secondary_ts:
            return
        self._last_secondary_ts = bar.ts_event
        if not self._last_primary_ts:
            self._reset_pullback(bar.ts_event)
            return
        if self._faulted or self._exit_pending or self._positions() or self._pending() or (bar.ts_event == self._last_primary_ts and self._last_primary_direction):
            self._reset_pullback(bar.ts_event)
            return
        if bar.ts_event <= self._pullback_flat_after:
            return
        state = self.indicators
        er = state.efficiency_ratio
        direction = state.stance if er is not None and er >= self.config.er_threshold else 0
        if (direction > 0 and not self.config.allow_long) or (direction < 0 and not self.config.allow_short):
            direction = 0
        signal = self._pullback.advance(bar.close.as_double(), direction, state.atr or 0.)
        if signal:
            self._reset_pullback(bar.ts_event)
            self._enter(signal, bar.close.as_double(), state.atr)

    def _on_signal_bar(self, bar):
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        values = self._advance(bar)
        if self._exit_pending:
            self._close()
            return
        positions = self._positions()
        if positions and (self._entry_atr <= 0 or float(positions[0].avg_px_open) <= 0):
            # Restart/reset protection must not wait for indicator warmup.
            self._faulted = True
            self._close()
            return
        if values is None:
            return
        previous, current, atr = values
        self._last_primary_direction = current
        close = bar.close.as_double()
        if positions:
            self._hold += 1
            entry = float(positions[0].avg_px_open)
            side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
            if getattr(self,'_best_close',None) is None or side*(close-self._best_close)>0:
                self._best_close=close
            if getattr(self.config,'signal_exit',False) and current and current!=side:
                self._reversal_direction=current
                self._close()
                return
            stop_atr, hold_limit = side_exit_parameters(self.config, side)
            hold_limit = getattr(self, "_entry_hold_limit", 0) or hold_limit
            if exit_required(
                close=close, entry=entry, entry_atr=self._entry_atr, side=side,
                stop_atr=stop_atr, min_stop_bps=self.config.min_stop_bps,
                hold=self._hold, limit=hold_limit,
            ):
                self._close()
            elif self.config.protective_stop:
                self._sync_protection()
            return
        if self._opening_pending:
            self._entry_wait += 1
            if self._entry_wait >= self.config.entry_expiry_bars:
                self.cancel_all_orders(self.config.instrument_id)
            return
        if self._faulted or self._pending():
            return
        direction = fresh_extension_direction(previous, current)
        if self._reversal_direction:
            queued=self._reversal_direction
            self._reversal_direction=0
            if getattr(self.indicators,'entry_stance',getattr(self.indicators,'stance',0))==queued:
                direction=queued
        if (direction == 1 and self.config.allow_long) or (direction == -1 and self.config.allow_short):
            self._enter(direction, close, atr)

    def _enter(self, direction, price, atr):
        if self._pending() or self._positions() or self._faulted:
            return
        price = price-direction*atr*self.config.limit_entry_atr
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
        if getattr(self.config, 'pullback_enabled', False):
            self._reset_pullback(self.clock.timestamp_ns())
        self._entry_atr = atr
        self._entry_hold_limit = self.config.max_hold_bars if direction > 0 else self.config.short_max_hold_bars
        self._hold = 0
        self._entry_wait = 0
        self._best_close = None
        if self.config.limit_entry_atr > 0:
            order = self.order_factory.limit(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL, quantity=qty, price=self.instrument.make_price(price), post_only=self.config.entry_post_only)
        else:
            order = self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL, quantity=qty)
        self.submit_order(order)

    def _sync_protection(self):
        """Native exits use actual average fill and actual remaining position.

        The reduce-only stop cannot open exposure. Partial fills resize its
        total quantity using cached remaining exposure plus its existing fills.
        """
        positions = self._positions()
        if not positions or self._exit_pending or self._faulted:
            return
        position = positions[0]
        if self._entry_atr <= 0 or float(position.avg_px_open) <= 0:
            self._faulted = True
            self._close()
            return
        side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
        c = self.config
        entry = float(position.avg_px_open)
        stop = max(self._entry_atr*(c.stop_atr if side > 0 else c.short_stop_atr), entry*c.min_stop_bps/10000)
        inflight = {order.client_order_id for order in self.cache.orders_inflight(instrument_id=c.instrument_id, strategy_id=self.id)}
        stop_level = entry-side*stop
        best = getattr(self, '_best_close', None)
        if c.trail_atr > 0 and best is not None and side*(best-entry) >= self._entry_atr*c.trail_activation_atr:
            candidate = best-side*self._entry_atr*c.trail_atr
            stop_level = max(stop_level, candidate) if side > 0 else min(stop_level, candidate)
        order = self.cache.order(self._stop_order_id) if self._stop_order_id is not None else None
        price = self.instrument.make_price(stop_level)
        if order is not None and not order.is_closed:
            if order.client_order_id in inflight or not order.is_open:
                return
            total = Decimal(str(order.filled_qty))+Decimal(str(position.quantity))
            quantity = self.instrument.make_qty(total, round_down=False)
            price = max(price, order.trigger_price) if side > 0 else min(price, order.trigger_price)
            if quantity != order.quantity or price != order.trigger_price:
                self.modify_order(order, quantity=quantity, trigger_price=price)
            return
        order = self.order_factory.stop_market(
            instrument_id=c.instrument_id,
            order_side=OrderSide.SELL if side > 0 else OrderSide.BUY,
            quantity=position.quantity, reduce_only=True, trigger_price=price,
        )
        self._stop_order_id = order.client_order_id
        self.submit_order(order)

    def on_order_filled(self, event):
        if self._positions():
            self._opening_pending = False
            self._entry_wait = 0
            if self.config.protective_stop:
                self._sync_protection()
        if not self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) and not self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            self._opening_pending = False

    def on_order_rejected(self, event):
        self._opening_pending = False
        self._faulted = True
        if self._positions():
            self._close()

    def on_order_denied(self, event):
        self._opening_pending = False
        self._faulted = True
        if self._positions():
            self._close()

    def on_order_canceled(self, event):
        self._opening_pending = False
        if getattr(self.config, 'pullback_enabled', False):
            self._reset_pullback(event.ts_event)
        # Cancellation ACK is the settlement boundary, not the next signal
        # bar. Once all siblings are terminal, close cached remaining exposure
        # immediately; _working_orders also prevents duplicate market closes.
        if self._exit_pending:
            self._close()

    def on_order_expired(self, event):
        self._opening_pending = False
        self._faulted = True
        if self._positions():
            self._close()

    def on_order_accepted(self, event):
        if self.config.protective_stop:
            self._sync_protection()

    def on_order_updated(self, event):
        if self.config.protective_stop:
            self._sync_protection()

    def on_position_changed(self, event):
        if self.config.protective_stop:
            self._sync_protection()

    def on_position_closed(self, event):
        if getattr(self.config, 'pullback_enabled', False):
            self._reset_pullback(event.ts_event)
        self._best_close=None
        if self.config.protective_stop:
            self.cancel_all_orders(self.config.instrument_id)
            self._stop_order_id = None
        self._entry_atr = 0.0
        self._entry_hold_limit = 0
        self._hold = 0
        if not self._positions() and not self._pending():
            self._exit_pending = False

    def on_stop(self):
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)
        if self.pullback_bar_type is not None:
            self.unsubscribe_bars(self.pullback_composite_type or self.pullback_bar_type)

    def on_reset(self):
        self.indicators = make_oscillator_state(self.config)
        self._exit_pending = self._opening_pending = False
        self._entry_atr = 0.0
        self._entry_hold_limit = 0
        self._hold = 0
        self._faulted = False
        self._entry_wait = 0
        self._stop_order_id = None
        self._best_close=None
        self._reversal_direction=0
        self._pullback.reset()
        self._pullback_flat_after = self._last_primary_ts = self._last_secondary_ts = 0
        self._last_primary_direction = 0
        self._deferred_secondary = None
