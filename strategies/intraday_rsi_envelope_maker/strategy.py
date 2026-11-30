"""RSI-conditioned EMA-envelope episodes with post-only managed-V3 entries."""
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

STRATEGY_SLUG = "intraday-rsi-envelope-maker"


class RsiEnvelopeState:
    """Causal EMA envelope with Wilder RSI and arithmetic ATR."""
    def __init__(self, lookback, atr_length):
        self.lookback, self.atr_length = lookback, atr_length
        self.previous_close = None
        self.mean = self.gain = self.loss = 0.0
        self.trs = deque(maxlen=atr_length)
        self.count = 0
        self.previous_score = None

    def advance(self, high, low, close):
        previous = self.previous_close
        delta = 0.0 if previous is None else close-previous
        self.mean = close if previous is None else self.mean + 2/(self.lookback+1)*(close-self.mean)
        self.gain += (max(delta,0)-self.gain)/self.lookback
        self.loss += (max(-delta,0)-self.loss)/self.lookback
        self.trs.append(high-low if previous is None else max(high-low,abs(high-previous),abs(low-previous)))
        self.previous_close = close
        self.count += 1
        if self.count < max(self.lookback*3,self.atr_length):
            return None
        atr = sum(self.trs)/len(self.trs)
        rsi = 100*self.gain/max(self.gain+self.loss,1e-12)
        # RSI conditions excursion strength; price must also deviate from EMA.
        score = (close-self.mean)/max(atr,close*1e-9) * abs(rsi-50)/25
        old = self.previous_score
        self.previous_score = score
        return old, score, atr


def excursion_fade_direction(previous, current, threshold):
    if previous is None or current is None:
        return 0
    if previous < threshold <= current:
        return -1
    if previous > -threshold >= current:
        return 1
    return 0


def exit_required(*, close, entry, entry_atr, side, stop_atr, min_stop_bps, hold, limit):
    if entry <= 0 or entry_atr <= 0:
        return True
    distance = max(entry_atr*stop_atr, entry*min_stop_bps/10000.0)
    move = side*(close-entry)
    return move <= -distance or hold >= limit


def side_exit_parameters(config, side):
    return (config.stop_atr, config.max_hold_bars) if side > 0 else (config.short_stop_atr, config.short_max_hold_bars)


class IntradayRsiEnvelopeMakerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "3-MINUTE-LAST-EXTERNAL"
    entry_offset_atr: PositiveFloat = 0.6
    entry_ttl_bars: PositiveInt = 5
    lookback: PositiveInt = 7
    atr_length: PositiveInt = 14
    deviation_atr: PositiveFloat = 0.7
    stop_atr: PositiveFloat = 5.0
    short_stop_atr: PositiveFloat = 5.0
    take_profit_atr: PositiveFloat = 3.0
    min_stop_bps: PositiveFloat = 20.0
    max_hold_bars: PositiveInt = 80
    short_max_hold_bars: PositiveInt = 80
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.9
    max_equivalent_leverage: PositiveFloat = 1.0


class IntradayRsiEnvelopeMaker(Strategy):
    """Fresh RSI-weighted EMA fades with passive entries/targets and managed risk exits."""
    def __init__(self, config: IntradayRsiEnvelopeMakerConfig):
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
        self.indicators = RsiEnvelopeState(config.lookback, config.atr_length)
        if timedelta(days=config.warmup_days) < self.signal_bar_type.spec.timedelta * max(config.lookback, config.atr_length):
            raise ValueError("warmup_days is shorter than the indicator horizon")
        self._exit_pending = False
        self._cancel_retry = False
        self._opening_pending = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_wait = 0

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
        first_request = not self._exit_pending
        self._exit_pending = True
        if (first_request or getattr(self, "_cancel_retry", False)) and self._working_orders():
            self._cancel_retry = False
            self.cancel_all_orders(self.config.instrument_id)
        if self._working_orders():
            return
        if self._positions():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._pending():
            self._exit_pending = False

    def on_bar(self, bar):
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
        close = bar.close.as_double()
        if positions:
            self._hold += 1
            entry = float(positions[0].avg_px_open)
            side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
            stop_atr, hold_limit = side_exit_parameters(self.config, side)
            if exit_required(
                close=close, entry=entry, entry_atr=self._entry_atr, side=side,
                stop_atr=stop_atr, min_stop_bps=self.config.min_stop_bps,
                hold=self._hold, limit=hold_limit,
            ):
                self._close()
            else:
                if self._opening_pending:
                    self.cancel_all_orders(self.config.instrument_id)
                elif not self._working_orders():
                    target = entry + side*self._entry_atr*self.config.take_profit_atr
                    self.submit_order(self.order_factory.limit(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.SELL if side > 0 else OrderSide.BUY,
                        quantity=positions[0].quantity,
                        price=self.instrument.make_price(target),
                        post_only=True, reduce_only=True))
            return
        if self._faulted:
            return
        if self._pending():
            self._entry_wait += 1
            if self._entry_wait >= self.config.entry_ttl_bars:
                self.cancel_all_orders(self.config.instrument_id)
            return
        direction = excursion_fade_direction(previous, current, self.config.deviation_atr)
        if (direction == 1 and self.config.allow_long) or (direction == -1 and self.config.allow_short):
            self._enter(direction, close, atr)

    def _enter(self, direction, price, atr):
        if self._pending() or self._positions() or self._faulted:
            return
        price = float(self.instrument.make_price(price-direction*atr*self.config.entry_offset_atr))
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
        self._entry_wait = 0
        self._entry_atr = atr
        self._hold = 0
        self.submit_order(self.order_factory.limit(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL, quantity=qty, price=self.instrument.make_price(price), post_only=True))

    def on_order_filled(self, event):
        if not self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) and not self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            self._opening_pending = False

    def on_order_rejected(self, event):
        self._opening_pending = False
        if self._positions():
            self._exit_pending = True
            self._cancel_retry = True
        else:
            self._entry_atr = 0.0

    def on_order_denied(self, event):
        self._opening_pending = False
        self._faulted = True
        if self._positions():
            self._exit_pending = True
            self._cancel_retry = True

    def on_order_canceled(self, event):
        self._opening_pending = False

    def on_order_cancel_rejected(self, event):
        # Never release uncertainty into a new opening. Retry cancellation at
        # the next completed bar, then close actual exposure once it settles.
        self._faulted = True
        self._exit_pending = True
        self._cancel_retry = True

    def on_order_expired(self, event):
        self._opening_pending = False
        self._faulted = True
        if self._positions():
            self._exit_pending = True
            self._cancel_retry = True

    def on_position_closed(self, event):
        self._entry_atr = 0.0
        self._hold = 0
        if not self._positions() and not self._pending():
            self._exit_pending = False

    def on_stop(self):
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self):
        self.indicators = RsiEnvelopeState(self.config.lookback, self.config.atr_length)
        self._exit_pending = self._opening_pending = False
        self._cancel_retry = False
        self._entry_atr = 0.0
        self._hold = 0
        self._faulted = False
        self._entry_wait = 0
