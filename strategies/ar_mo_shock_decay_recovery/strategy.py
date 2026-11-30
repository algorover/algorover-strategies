"""An outsized directional true-range shock arms a finite recovery episode.

A smaller-range candle must retrace a share of the shock before a passive quote.
Causal trend context can select a countertrend-shock fade or an aligned-impulse
continuation after that observed pullback; no stance is repeatedly reopened.
Optional maker-first timeouts quote one tick from the completed close and request
latched market fallback on the next signal bar. Stop/opposite/fault exits stay market.
"""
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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ar-mo-shock-decay-recovery"


class SignalState:
    """Causal completed-bar episode detector."""
    def __init__(self, lookback, atr_length, trend_slope_bars=12):
        self.lookback, self.atr_length = lookback, atr_length
        self.previous_close = self.atr = None
        self.count = 0
        self.follow_shock = False
        self.trend_aligned_episode = False
        self.continuation_strength_atr = 0.0
        self.trend_filter = False
        self.trend_length = 32
        self.trend_strength_atr = 0.0
        self.trend_mode = "location"
        self.trend_slope_bars = trend_slope_bars
        self.trend_history = deque(maxlen=trend_slope_bars+1)
        self.trend = None
        self.shock_atr = 1.8
        self.shock_body_atr = 1.0
        self.decay_ratio = 0.85
        self.threshold = 20
        self.wait_bars = 5
        self.armed_side = self.armed_age = self.armed_level = self.shock_range = 0

    def advance(self, high, low, close, volume=0.0):
        previous = self.previous_close
        delta = 0.0 if previous is None else close-previous
        tr = high-low if previous is None else max(high-low, abs(high-previous), abs(low-previous))
        prior_atr = self.atr
        self.atr = tr if prior_atr is None else prior_atr+(tr-prior_atr)/self.atr_length
        self.trend = close if self.trend is None else self.trend+2/(self.trend_length+1)*(close-self.trend)
        self.trend_history.append(self.trend)
        self.previous_close = close
        self.count += 1
        if self.count < max(self.lookback*3,self.atr_length):
            return None
        direction = 0
        if self.armed_side:
            self.armed_age += 1
            if self.armed_side*(close-self.armed_level) >= self.threshold/100*self.shock_range and tr < self.shock_range*self.decay_ratio:
                direction = self.armed_side
                self.armed_side = 0
            elif self.armed_age >= self.wait_bars:
                self.armed_side = 0
        if not direction and not self.armed_side and prior_atr and tr > prior_atr*self.shock_atr and abs(delta) > prior_atr*self.shock_body_atr:
            self.armed_side = -1 if delta > 0 else 1
            self.armed_level = close
            self.armed_age = 0
            self.shock_range = tr
        if self.follow_shock:
            direction = -direction
        if self.trend_filter:
            if self.count < self.trend_length:
                direction = 0
            elif self.trend_mode == "slope" and len(self.trend_history) < self.trend_slope_bars+1:
                direction = 0
            else:
                context = self.trend-self.trend_history[0] if self.trend_mode == "slope" else close-self.trend
                if self.trend_aligned_episode and direction*context < 0:
                    direction = -direction if abs(context) >= self.continuation_strength_atr*self.atr else 0
                if direction*context < self.trend_strength_atr*self.atr:
                    direction = 0
        return direction, self.atr


def opposite_signal_exit(direction, side, enabled):
    """Only a fresh opposite market-derived episode invalidates the position."""
    return bool(enabled and direction == -side)


def exit_required(*, close, entry, entry_atr, side, stop_atr, min_stop_bps, hold, limit):
    if entry <= 0 or entry_atr <= 0:
        return True
    distance = max(entry_atr*stop_atr, entry*min_stop_bps/10000.0)
    move = side*(close-entry)
    return move <= -distance or hold >= limit


def side_exit_parameters(config, side):
    return (config.stop_atr, config.max_hold_bars) if side > 0 else (config.short_stop_atr, config.short_max_hold_bars)


class ArMoShockDecayRecoveryConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "3-MINUTE-LAST-INTERNAL"
    lookback: PositiveInt = 12
    atr_length: PositiveInt = 14
    signal_threshold: PositiveFloat = 20
    episode_wait_bars: PositiveInt = 5
    stop_atr: PositiveFloat = 5.0
    short_stop_atr: PositiveFloat = 5.0
    take_profit_atr: PositiveFloat = 3.0
    min_stop_bps: PositiveFloat = 20.0
    max_hold_bars: PositiveInt = 40
    short_max_hold_bars: PositiveInt = 40
    entry_offset_bps: PositiveFloat = 2.0
    volatility_capped_entry: bool = False
    entry_offset_atr: PositiveFloat = 0.5
    min_entry_offset_bps: PositiveFloat = 2.0
    entry_ttl_bars: PositiveInt = 1
    allow_long: bool = True
    allow_short: bool = True
    exit_on_opposite_signal: bool = False
    passive_time_exit: bool = False
    shock_atr: PositiveFloat = 1.8
    shock_body_atr: PositiveFloat = 1.0
    decay_ratio: PositiveFloat = 0.85
    follow_shock: bool = False
    trend_aligned_episode: bool = False
    continuation_strength_atr: float = 0.0
    trend_filter: bool = False
    trend_length: PositiveInt = 32
    trend_strength_atr: float = 0.0
    trend_mode: str = "location"
    trend_slope_bars: PositiveInt = 12
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.65
    max_equivalent_leverage: PositiveFloat = 1.0


class ArMoShockDecayRecovery(Strategy):
    """Shock Decay Recovery with managed post-only entry and actual-position exits.

    Candle replay cannot establish queue priority or guaranteed fills.
    """
    def __init__(self, config: ArMoShockDecayRecoveryConfig):
        super().__init__(config)
        if config.leverage < 1 or config.order_fraction > 1:
            raise ValueError("invalid managed sizing")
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
        if config.volatility_capped_entry and config.min_entry_offset_bps > config.entry_offset_bps:
            raise ValueError("minimum entry discount must not exceed its nominal maximum")
        if not 0 <= config.trend_strength_atr < float("inf"):
            raise ValueError("trend_strength_atr must be finite and non-negative")
        if not 0 <= config.continuation_strength_atr < float("inf"):
            raise ValueError("continuation_strength_atr must be finite and non-negative")
        if config.trend_mode not in ("location", "slope"):
            raise ValueError("trend_mode must be location or slope")
        if config.trend_aligned_episode and (not config.trend_filter or config.follow_shock):
            raise ValueError("adaptive episodes require trend context and exclude fixed continuation mode")
        self.signal_bar_type = config.bar_type if requested.spec.timedelta == config.bar_type.spec.timedelta else requested
        self.composite_bar_type = None
        if self.signal_bar_type != config.bar_type:
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(f"{self.signal_bar_type}@{source_prefix}-{source_origin}")
        self.indicators = SignalState(config.lookback, config.atr_length, config.trend_slope_bars)
        self.indicators.threshold = config.signal_threshold
        self.indicators.wait_bars = config.episode_wait_bars
        self.indicators.shock_atr = config.shock_atr
        self.indicators.shock_body_atr = config.shock_body_atr
        self.indicators.decay_ratio = config.decay_ratio
        self.indicators.follow_shock = config.follow_shock
        self.indicators.trend_aligned_episode = config.trend_aligned_episode
        self.indicators.continuation_strength_atr = config.continuation_strength_atr
        self.indicators.trend_filter = config.trend_filter
        self.indicators.trend_length = config.trend_length
        self.indicators.trend_strength_atr = config.trend_strength_atr
        self.indicators.trend_mode = config.trend_mode
        if timedelta(days=config.warmup_days) < self.signal_bar_type.spec.timedelta * max(config.lookback, config.atr_length):
            raise ValueError("warmup_days is shorter than the indicator horizon")
        self._exit_pending = False
        self._opening_pending = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_age = 0
        self._entry_side = 0
        self._last_bar_ns = None
        self._cancel_retry = False
        self._soft_exit_pending = self._soft_exit_submitted = False
        self._soft_exit_price = 0.0
        self._soft_exit_side = 0

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        if self._positions() or self._working_orders():
            self._faulted = True
            self._close()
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
        self._soft_exit_pending = self._soft_exit_submitted = False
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
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not self._pending():
                self._exit_pending = False
        finally:
            self._draining_exit = False

    def _soft_close(self, price, side):
        """One actual-quantity passive timeout quote; the next bar uses _close."""
        if self._exit_pending:
            self._close()
            return
        first_request = not getattr(self, "_soft_exit_pending", False)
        if first_request:
            self._soft_exit_pending = True
            self._soft_exit_submitted = False
            self._soft_exit_price, self._soft_exit_side = price, side
            if self._working_orders():
                self.cancel_all_orders(self.config.instrument_id)
        if self._working_orders() or self._soft_exit_submitted:
            return
        positions = self._positions()
        if not positions:
            self._soft_exit_pending = False
            return
        quantity = float(positions[0].quantity)
        tick = float(self.instrument.price_increment)
        quote = self.instrument.make_price(self._soft_exit_price+self._soft_exit_side*tick)
        if quantity <= 0 or float(quote) <= 0:
            self._faulted = True
            self._close()
            return
        self._soft_exit_submitted = True
        self.submit_order(self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if self._soft_exit_side > 0 else OrderSide.BUY,
            quantity=self.instrument.make_qty(quantity, round_down=True),
            price=quote, post_only=True, reduce_only=True))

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
        if getattr(self, "_soft_exit_pending", False):
            self._close()
            return
        if values is None:
            return
        direction, atr = values
        close = bar.close.as_double()
        if not positions and self._opening_pending and direction == -getattr(self, "_entry_side", 0) and direction:
            # A new opposite episode supersedes, rather than revives, an old quote.
            self.cancel_all_orders(self.config.instrument_id)
            return
        if positions:
            self._hold += 1
            entry = float(positions[0].avg_px_open)
            side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
            stop_atr, hold_limit = side_exit_parameters(self.config, side)
            hard_exit = exit_required(
                close=close, entry=entry, entry_atr=self._entry_atr, side=side,
                stop_atr=stop_atr, min_stop_bps=self.config.min_stop_bps,
                hold=0, limit=hold_limit,
            ) or opposite_signal_exit(direction, side, self.config.exit_on_opposite_signal)
            if hard_exit:
                self._close()
            elif self._hold >= hold_limit:
                if getattr(self.config, "passive_time_exit", False):
                    self._soft_close(close, side)
                else:
                    self._close()
            elif not self._working_orders():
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
        if (direction == 1 and self.config.allow_long) or (direction == -1 and self.config.allow_short):
            self._enter(direction, close, atr)

    def _enter(self, direction, price, atr):
        if self._pending() or self._positions() or self._faulted:
            return
        offset_bps = self.config.entry_offset_bps
        if getattr(self.config, "volatility_capped_entry", False):
            offset_bps = max(self.config.min_entry_offset_bps, min(offset_bps, atr/price*10000*self.config.entry_offset_atr))
        limit_price = self.instrument.make_price(price*(1-direction*offset_bps/10000))
        if getattr(self.config, "volatility_capped_entry", False) and direction*(price-float(limit_price)) <= 0:
            limit_price = self.instrument.make_price(price-direction*float(self.instrument.price_increment))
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
        self._entry_side = direction
        self._entry_atr = atr
        self._hold = 0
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
        if not self._exit_pending:
            self._close()

    def on_order_canceled(self, event):
        self._opening_pending = False
        if self._exit_pending or self._faulted:
            self._close()
        elif getattr(self, "_soft_exit_pending", False):
            self._soft_close(self._soft_exit_price, self._soft_exit_side)

    def on_order_cancel_rejected(self, event):
        # Do not abandon a stopped position behind an uncancelled profit order.
        self._faulted = True
        self._soft_exit_pending = self._soft_exit_submitted = False
        self._exit_pending = True
        self._cancel_retry = True

    def on_order_expired(self, event):
        self._opening_pending = False
        self._faulted = True
        if not self._exit_pending:
            self._close()

    def on_position_closed(self, event):
        self._entry_side = 0
        self._soft_exit_pending = self._soft_exit_submitted = False
        self._soft_exit_price = 0.0
        self._soft_exit_side = 0
        self._entry_atr = 0.0
        self._hold = 0
        if not self._positions() and not self._pending():
            self._exit_pending = False

    def on_stop(self):
        # Do not race an asynchronous opening cancellation with a blind close.
        # Fill/cancel callbacks continue draining the latched actual position.
        self._faulted = True
        self._close()
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self):
        self.indicators = SignalState(self.config.lookback, self.config.atr_length, self.config.trend_slope_bars)
        self.indicators.threshold = self.config.signal_threshold
        self.indicators.wait_bars = self.config.episode_wait_bars
        self.indicators.shock_atr = self.config.shock_atr
        self.indicators.shock_body_atr = self.config.shock_body_atr
        self.indicators.decay_ratio = self.config.decay_ratio
        self.indicators.follow_shock = self.config.follow_shock
        self.indicators.trend_aligned_episode = self.config.trend_aligned_episode
        self.indicators.continuation_strength_atr = self.config.continuation_strength_atr
        self.indicators.trend_filter = self.config.trend_filter
        self.indicators.trend_length = self.config.trend_length
        self.indicators.trend_strength_atr = self.config.trend_strength_atr
        self.indicators.trend_mode = self.config.trend_mode
        self._exit_pending = self._opening_pending = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_age = 0
        self._entry_side = 0
        self._last_bar_ns = None
        self._cancel_retry = False
        self._soft_exit_pending = self._soft_exit_submitted = False
        self._soft_exit_price = 0.0
        self._soft_exit_side = 0

