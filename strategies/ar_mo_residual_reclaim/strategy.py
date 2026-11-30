"""Directional SOL residual reclaim using synchronized BTC reference data; not hedged."""
from __future__ import annotations

from math import log

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ar-mo-residual-reclaim"


class SignalState:
    """Constant-state, past-only BTC-reference residual excursion/reclaim."""
    def __init__(self, lookback, atr_length):
        self.lookback, self.atr_length = lookback, atr_length
        self.previous_close = self.previous_reference = self.atr = None
        self.rx = self.ry = self.rxx = self.rxy = 0.0
        self.x = self.y = self.xx = self.yy = self.xy = 0.0
        self.reference_trend = None
        self.count = 0
        self.threshold = 1.5
        self.reclaim_z = 0.25
        self.rearm_ratio = 0.5
        self.fee_floor_bps = 10.0
        self.wait_bars = 6
        self.reference_trend_length = 24
        self.require_reference_alignment = True
        self.follow_residual = False
        self.innovation_residual = False
        self.spread = self.spread_mean = self.spread_second = 0.0
        self.armed_side = self.armed_age = 0
        self.armed_beta = self.armed_mean = self.armed_sigma = 0.0
        self.armed_peak = 0.0
        self.can_arm = True
        self.signal_beta = self.signal_mean = self.signal_sigma = 0.0
        self.forecast = 0.0
        self.regime = "relative_reclaim"

    def advance(self, high, low, close, volume=0.0, reference_close=None):
        if reference_close is None or min(close, reference_close) <= 0:
            return None
        previous, previous_reference = self.previous_close, self.previous_reference
        tr = high-low if previous is None else max(high-low, abs(high-previous), abs(low-previous))
        self.atr = tr if self.atr is None else self.atr+(tr-self.atr)/self.atr_length
        px, py = log(reference_close), log(close)
        beta = max(0.2, min(3.0, (self.rxy-self.rx*self.ry)/max(self.rxx-self.rx*self.rx, 1e-18)))
        if previous is not None:
            # Today's innovation uses only the beta fitted before today's returns.
            self.spread += log(close/previous)-beta*log(reference_close/previous_reference)
        direction = 0
        if self.count >= max(3*self.lookback, self.atr_length):
            if self.innovation_residual:
                excursion = self.spread-self.spread_mean
                mean = py-beta*px-excursion
                variance = max(self.spread_second-self.spread_mean*self.spread_mean, 0.0)
            else:
                mean = self.y-beta*self.x
                variance = max(self.yy-self.y*self.y+beta*beta*(self.xx-self.x*self.x)-2*beta*(self.xy-self.x*self.y), 0.0)
            sigma = variance**0.5
            z = (py-beta*px-mean)/max(sigma, 1e-12)
            if abs(z) < self.threshold*self.rearm_ratio:
                self.can_arm = True
            if self.armed_side:
                self.armed_age += 1
                residual = py-self.armed_beta*px-self.armed_mean
                armed_z = residual/max(self.armed_sigma, 1e-12)
                extremeness = -self.armed_side*armed_z
                self.armed_peak = max(self.armed_peak, extremeness)
                if self.armed_peak-extremeness >= self.reclaim_z:
                    candidate = self.armed_side
                    remaining = -candidate*residual
                    if self.follow_residual:
                        candidate = -candidate
                    aligned = not self.require_reference_alignment or candidate*(reference_close-self.reference_trend) > 0
                    if remaining*10000 >= self.fee_floor_bps and aligned:
                        direction = candidate
                        self.signal_beta, self.signal_mean, self.signal_sigma = self.armed_beta, self.armed_mean, self.armed_sigma
                        self.forecast = candidate*remaining
                        self.regime = "relative_pullback_continuation" if self.follow_residual else "relative_reclaim"
                        if self.innovation_residual:
                            self.regime = "innovation_"+self.regime
                    self.armed_side = 0
                elif self.armed_age >= self.wait_bars:
                    self.armed_side = 0
            if not direction and not self.armed_side and self.can_arm and sigma > 1e-10 and abs(z) >= self.threshold and abs(z)*sigma*10000 >= self.fee_floor_bps:
                self.armed_side = -1 if z > 0 else 1
                self.armed_beta, self.armed_mean, self.armed_sigma = beta, mean, sigma
                self.armed_age = 0
                self.armed_peak = abs(z)
                self.can_arm = False
        alpha = 2/(self.lookback+1)
        self.spread_mean += alpha*(self.spread-self.spread_mean)
        self.spread_second += alpha*(self.spread*self.spread-self.spread_second)
        if previous is None:
            self.x, self.y, self.xx, self.yy, self.xy = px, py, px*px, py*py, px*py
            self.reference_trend = reference_close
        else:
            rx = (reference_close-previous_reference)/previous_reference
            ry = (close-previous)/previous
            for field, value in (("rx", rx), ("ry", ry), ("rxx", rx*rx), ("rxy", rx*ry), ("x", px), ("y", py), ("xx", px*px), ("yy", py*py), ("xy", px*py)):
                old = getattr(self, field)
                setattr(self, field, old+alpha*(value-old))
            self.reference_trend += 2/(self.reference_trend_length+1)*(reference_close-self.reference_trend)
        self.previous_close, self.previous_reference = close, reference_close
        self.count += 1
        return None if self.count <= max(3*self.lookback, self.atr_length) else (direction, self.atr)


def opposite_signal_exit(direction, side, enabled):
    """Only a fresh opposite market-derived episode invalidates the position."""
    return bool(enabled and direction == -side)


def residual_basis_exit(residual, side, continuation):
    """Reversion takes the frozen mean; continuation fails if its advantage is lost."""
    return side*residual <= 0 if continuation else side*residual >= 0


def exit_required(*, close, entry, entry_atr, side, stop_atr, min_stop_bps, hold, limit):
    if entry <= 0 or entry_atr <= 0:
        return True
    distance = max(entry_atr*stop_atr, entry*min_stop_bps/10000.0)
    move = side*(close-entry)
    return move <= -distance or hold >= limit


def side_exit_parameters(config, side):
    return (config.stop_atr, config.max_hold_bars) if side > 0 else (config.short_stop_atr, config.short_max_hold_bars)


class ArMoResidualReclaimConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reference_instrument_id: InstrumentId
    reference_bar_type: BarType
    signal_bar_spec: str = "5-MINUTE-LAST-INTERNAL"
    lookback: PositiveInt = 24
    atr_length: PositiveInt = 14
    signal_threshold: PositiveFloat = 1.5
    reclaim_z: PositiveFloat = 0.25
    fee_floor_bps: PositiveFloat = 10.0
    episode_wait_bars: PositiveInt = 6
    reference_trend_length: PositiveInt = 24
    require_reference_alignment: bool = True
    follow_residual: bool = False
    innovation_residual: bool = False
    rearm_ratio: float = 0.5
    stop_atr: PositiveFloat = 2.0
    short_stop_atr: PositiveFloat = 2.0
    take_profit_atr: PositiveFloat = 1.5
    min_stop_bps: PositiveFloat = 20.0
    max_hold_bars: PositiveInt = 12
    short_max_hold_bars: PositiveInt = 12
    entry_offset_bps: PositiveFloat = 2.0
    entry_ttl_bars: PositiveInt = 1
    allow_long: bool = True
    allow_short: bool = True
    exit_on_opposite_signal: bool = True
    passive_nonrisk_exit: bool = False
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 1.0


class ArMoResidualReclaim(Strategy):
    """Directional SOL residual reclaim with synchronized BTC reference data.

    Native OHLC replay cannot prove live queue priority or guaranteed fills.
    """
    def __init__(self, config: ArMoResidualReclaimConfig):
        super().__init__(config)
        if config.leverage < 1 or config.order_fraction > 1 or not (config.allow_long or config.allow_short):
            raise ValueError("invalid managed sizing")
        if config.lookback < 4 or config.signal_threshold <= config.reclaim_z or config.fee_floor_bps < 7:
            raise ValueError("invalid residual horizon, reclaim levels or fee floor")
        if not 0 < config.rearm_ratio < 1:
            raise ValueError("rearm_ratio must be strictly between zero and one")
        if config.reference_instrument_id == config.instrument_id or config.reference_instrument_id.venue != config.instrument_id.venue:
            raise ValueError("reference must be a different instrument on the same venue")
        if config.reference_bar_type.instrument_id != config.reference_instrument_id or config.reference_bar_type.spec.timedelta != config.bar_type.spec.timedelta:
            raise ValueError("reference feed identity and interval must match the declared reference")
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

        reference_requested = BarType.from_str(f"{config.reference_instrument_id}-{config.signal_bar_spec}")
        if reference_requested.spec.price_type != config.reference_bar_type.spec.price_type:
            raise ValueError("reference signal and input price types must match")
        self.reference_signal_bar_type = config.reference_bar_type if reference_requested.spec.timedelta == config.reference_bar_type.spec.timedelta else reference_requested
        self.reference_composite_bar_type = None
        if self.reference_signal_bar_type != config.reference_bar_type:
            source_spec = str(config.reference_bar_type).removeprefix(f"{config.reference_instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.reference_composite_bar_type = BarType.from_str(f"{self.reference_signal_bar_type}@{source_prefix}-{source_origin}")
        self._pair_bars, self._pair_seen = {}, {}
        self._last_pair_ns = None
        self._reference_close = None
        self._entry_beta = self._entry_mean = self._entry_sigma = 0.0
        self.indicators = SignalState(config.lookback, config.atr_length)
        self.indicators.threshold = config.signal_threshold
        self.indicators.reclaim_z = config.reclaim_z
        self.indicators.fee_floor_bps = config.fee_floor_bps
        self.indicators.reference_trend_length = config.reference_trend_length
        self.indicators.require_reference_alignment = config.require_reference_alignment
        self.indicators.follow_residual = config.follow_residual
        self.indicators.innovation_residual = config.innovation_residual
        self.indicators.rearm_ratio = config.rearm_ratio
        self.indicators.wait_bars = config.episode_wait_bars
        self._exit_pending = False
        self._opening_pending = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_age = 0
        self._last_bar_ns = None
        self._cancel_retry = False
        self._soft_exit_pending = self._soft_exit_submitted = False
        self._soft_exit_price = 0.0
        self._soft_exit_side = 0

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        reference = self.cache.instrument(self.config.reference_instrument_id)
        if self.instrument is None or reference is None:
            self.stop()
            return
        if self._positions() or self._working_orders():
            self._faulted = True
            self._close()
        # Cold initialization avoids mixing asynchronous historical response batches.
        for signal, composite in ((self.signal_bar_type, self.composite_bar_type),
                                  (self.reference_signal_bar_type, self.reference_composite_bar_type)):
            self.subscribe_bars(composite or signal, params={"skip_first_non_full_bar": True} if composite else None)

    def _advance(self, bar):
        return self.indicators.advance(bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.volume.as_double(), reference_close=self._reference_close)

    def on_historical_data(self, data):
        # Signals initialize only from timestamp-synchronized completed bars.
        return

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
        """One actual-quantity passive non-risk quote, then next-bar fallback."""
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
        quote = self.instrument.make_price(self._soft_exit_price+self._soft_exit_side*float(self.instrument.price_increment))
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

    def _synchronized_bar(self, bar):
        if bar.bar_type not in (self.signal_bar_type, self.reference_signal_bar_type):
            return None
        instrument_id = bar.bar_type.instrument_id
        timestamp = bar.ts_event
        interval_ns = int(self.signal_bar_type.spec.timedelta.total_seconds()*1_000_000_000)
        previous = self._pair_seen.get(instrument_id)
        if previous is not None:
            if timestamp == previous:
                return None
            if timestamp < previous or timestamp-previous > 2*interval_ns:
                self._faulted = True
                self._close()
                return None
        self._pair_seen[instrument_id] = timestamp
        self._pair_bars[instrument_id] = bar
        trade = self._pair_bars.get(self.config.instrument_id)
        reference = self._pair_bars.get(self.config.reference_instrument_id)
        if trade is None or reference is None:
            return None
        if trade.ts_event != reference.ts_event:
            if abs(trade.ts_event-reference.ts_event) > 2*interval_ns:
                self._faulted = True
                self._close()
            return None
        if self._last_pair_ns is not None and timestamp <= self._last_pair_ns:
            return None
        self._last_pair_ns = timestamp
        return trade, reference

    def on_bar(self, bar):
        paired = self._synchronized_bar(bar)
        if paired is None or self.instrument is None:
            return
        bar, reference = paired
        self._reference_close = reference.close.as_double()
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
        if positions:
            self._hold += 1
            entry = float(positions[0].avg_px_open)
            side = 1 if positions[0].is_long else -1
            stop_atr, hold_limit = side_exit_parameters(self.config, side)
            frozen_mean_reclaimed = self._entry_sigma > 0 and residual_basis_exit(log(close)-self._entry_beta*log(self._reference_close)-self._entry_mean, side, self.config.follow_residual)
            profitable = side*(close-entry) >= entry*self.config.fee_floor_bps/10000
            hard_exit = exit_required(
                close=close, entry=entry, entry_atr=self._entry_atr, side=side,
                stop_atr=stop_atr, min_stop_bps=self.config.min_stop_bps,
                hold=0, limit=hold_limit,
            ) or opposite_signal_exit(direction, side, self.config.exit_on_opposite_signal) or (frozen_mean_reclaimed and (self.config.follow_residual or not profitable))
            if hard_exit:
                self._close()
            elif self._hold >= hold_limit or frozen_mean_reclaimed:
                if self.config.passive_nonrisk_exit:
                    self._soft_close(close, side)
                else:
                    self._close()
            elif not self._working_orders():
                target = self.instrument.make_price(entry+side*self._entry_atr*self.config.take_profit_atr)
                if side*(close-float(target)) >= 0:
                    if self.config.passive_nonrisk_exit:
                        self._soft_close(close, side)
                    else:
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
        limit_price = self.instrument.make_price(price*(1-direction*self.config.entry_offset_bps/10000))
        price = float(limit_price)
        try:
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, [self.config.instrument_id, self.config.reference_instrument_id], fallback_price=price)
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
        self._entry_beta = self.indicators.signal_beta
        self._entry_mean = self.indicators.signal_mean
        self._entry_sigma = self.indicators.signal_sigma
        self._hold = 0
        self.submit_order(self.order_factory.limit(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL, quantity=qty, price=limit_price, post_only=True, tags=["residual_state:"+self.indicators.regime, "residual_bps:"+str(round(self.indicators.forecast*10000, 6))]))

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
        self.unsubscribe_bars(self.reference_composite_bar_type or self.reference_signal_bar_type)

    def on_reset(self):
        self._pair_bars, self._pair_seen = {}, {}
        self._last_pair_ns = self._reference_close = None
        self._entry_beta = self._entry_mean = self._entry_sigma = 0.0
        self.indicators = SignalState(self.config.lookback, self.config.atr_length)
        self.indicators.threshold = self.config.signal_threshold
        self.indicators.reclaim_z = self.config.reclaim_z
        self.indicators.fee_floor_bps = self.config.fee_floor_bps
        self.indicators.reference_trend_length = self.config.reference_trend_length
        self.indicators.require_reference_alignment = self.config.require_reference_alignment
        self.indicators.follow_residual = self.config.follow_residual
        self.indicators.innovation_residual = self.config.innovation_residual
        self.indicators.rearm_ratio = self.config.rearm_ratio
        self.indicators.wait_bars = self.config.episode_wait_bars
        self._exit_pending = self._opening_pending = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_age = 0
        self._last_bar_ns = None
        self._cancel_retry = False
        self._soft_exit_pending = self._soft_exit_submitted = False
        self._soft_exit_price = 0.0
        self._soft_exit_side = 0



