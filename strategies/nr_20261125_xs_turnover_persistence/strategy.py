"""Trades relative turnover persistence aligned with prior relative price trend."""
from collections import deque
from math import isfinite, log

from algorover_backtest_core.exposure_gate import account_exposure_snapshot, reserved_opening_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (OrderSizingError, OrderSizingErrorCode, capital_fraction_decision,
    round_order_quantity, validate_order_minimums)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from .signals import Aggregator, Matcher


def relative_move_bps(prices, entries, buy_index):
    if any(not isfinite(value) or value <= 0 for value in (*prices, *entries)) or buy_index not in (0, 1):
        raise ValueError('invalid relative exit state')
    return (1 if buy_index == 0 else -1) * (log(prices[0]/entries[0]) - log(prices[1]/entries[1])) * 10000


class PairConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_ids: tuple[InstrumentId, InstrumentId]
    bar_types: tuple[BarType, BarType]
    allowed_long_instrument_ids: tuple[InstrumentId, ...] = ()
    lookback: int = 24
    signal_interval_minutes: int = 30
    score_threshold: float = .3
    reverse_signal: bool = False
    entry_ttl: int = 3
    max_hold: int = 60
    stop_bps: float = 60
    relative_take_profit_bps: float = 120
    relative_stop_loss_bps: float = 60
    initial_capital: float = 100000
    leverage: float = 1
    order_fraction: float = .4
    max_equivalent_leverage: float = 1
    max_total_exposure_fraction: float = 1


class PairStrategy(Strategy):
    slug = 'nr-20261125-xs-turnover-persistence'

    def __init__(self, config):
        super().__init__(config)
        if not 0 < config.score_threshold < 2:
            raise ValueError("correlation-gap threshold must lie between zero and two")
        ids, bars = config.instrument_ids, config.bar_types
        if (len(ids) != 2 or len(set(ids)) != 2 or len(bars) != 2
                or ids[0].venue != ids[1].venue
                or any(b.instrument_id != i for i, b in zip(ids, bars))
                or any(i not in ids for i in config.allowed_long_instrument_ids)
                or len(set(config.allowed_long_instrument_ids)) != len(config.allowed_long_instrument_ids)
                or config.oms_type != 'NETTING' or config.lookback < 12
                or config.signal_interval_minutes < 1
                or any(b.spec.timedelta.total_seconds() != 60 for b in bars)
                or config.score_threshold <= 0 or config.entry_ttl <= 0 or config.max_hold <= 0
                or config.stop_bps <= 0 or config.leverage < 1 or config.max_equivalent_leverage <= 0
                or config.relative_take_profit_bps <= 0 or config.relative_stop_loss_bps <= 0
                or not 0 < config.order_fraction <= .5):
            raise ValueError('invalid same-venue paired configuration')
        self.instruments = []
        self.bars = {}
        self.history = deque(maxlen=config.lookback)
        self.aggregator = Aggregator(config.signal_interval_minutes, config.lookback)
        self.matcher = Matcher(config.score_threshold, config.lookback)
        self.phase = 'flat'
        self.fault = False
        self.uncertain = False
        self.orders = {}
        self.current_episode_orders = set()
        self.targets = [0.0, 0.0]
        self.cancel_wait = set()
        self.started_at = 0
        self.last_decision = 0
        self.buy_index = None
        self.entry_prices = None
        self.draining = False

    def on_start(self):
        self.instruments = [self.cache.instrument(i) for i in self.config.instrument_ids]
        if any(i is None or i.is_inverse for i in self.instruments):
            self.stop()
            return
        if (len({str(i.quote_currency) for i in self.instruments}) != 1
                or len({str(getattr(i, 'settlement_currency', i.quote_currency)) for i in self.instruments}) != 1):
            self.stop()
            return
        if self.cache.positions_open() or self.cache.orders_open() or self.cache.orders_inflight():
            self.fault = True
            return
        for bar in self.config.bar_types:
            self.subscribe_bars(bar)

    def positions(self, index):
        return self.cache.positions_open(instrument_id=self.config.instrument_ids[index], strategy_id=self.id)

    def active(self):
        return [o for i in self.config.instrument_ids for o in
                (list(self.cache.orders_open(instrument_id=i, strategy_id=self.id)) +
                 list(self.cache.orders_inflight(instrument_id=i, strategy_id=self.id)))]

    def on_bar(self, bar):
        if bar.bar_type not in self.config.bar_types or len(self.instruments) != 2:
            return
        index = self.config.bar_types.index(bar.bar_type)
        if index in self.bars and bar.ts_event <= self.bars[index].ts_event:
            self.fault = True
            self.exit_pair()
            return
        self.bars[index] = bar
        if len(self.bars) == 2 and abs(self.bars[0].ts_event - self.bars[1].ts_event) > 120_000_000_000:
            self.fault = True
            self.exit_pair()
            return
        if len(self.bars) != 2 or self.bars[0].ts_event != self.bars[1].ts_event:
            return
        now = bar.ts_event
        if now == self.last_decision:
            return
        self.last_decision = now
        try:
            values = [tuple(float(getattr(self.bars[i], field)) for field in ('high', 'low', 'close', 'volume')) for i in range(2)]
        except (AttributeError, TypeError, ValueError, OverflowError):
            self.fault = True
            self.exit_pair()
            return
        if any(not all(isfinite(v) for v in row) or row[1] <= 0 or not row[0] >= row[2] >= row[1] or row[3] < 0 for row in values):
            self.fault = True
            self.exit_pair()
            return
        prices = tuple(row[2] for row in values)
        try:
            scores = self.aggregator.advance(now, (self.bars[0], self.bars[1]))
        except ValueError:
            self.fault = True
            self.exit_pair()
            return
        if self.aggregator.gap:
            self.matcher.reset()
            self.history.clear()
        matched = self.matcher.advance(scores) if scores is not None else None
        positions = [self.positions(i) for i in range(2)]
        if self.phase == 'exiting':
            self.exit_pair()
        elif self.phase == 'opening':
            complete = all(len(positions[i]) == 1 and
                abs(float(positions[i][0].quantity) - self.targets[i]) < 1e-9 and
                positions[i][0].is_long == (i == self.buy_index) for i in range(2))
            if complete and not self.active():
                self.phase = 'holding'
                self.started_at = now
                self.entry_prices = tuple(float(p[0].avg_px_open) for p in positions)
            elif now - self.started_at >= self.config.entry_ttl * 60_000_000_000:
                self.exit_pair()
        elif self.phase == 'holding':
            if not all(positions):
                self.fault = True
                self.exit_pair()
            else:
                if self.entry_prices is None or any(not isfinite(price) or price <= 0 for price in self.entry_prices):
                    self.fault = True
                    self.exit_pair()
                    return
                relative = relative_move_bps(prices, self.entry_prices, self.buy_index)
                signed = [(1 if i == self.buy_index else -1) * (prices[i] / self.entry_prices[i] - 1) for i in range(2)]
                if (relative >= self.config.relative_take_profit_bps
                        or relative <= -self.config.relative_stop_loss_bps
                        or min(signed) * 10000 <= -self.config.stop_bps
                        or now - self.started_at >= self.config.max_hold * 60_000_000_000):
                    self.exit_pair()
        elif scores is not None and not self.fault and not self.active() and not any(positions) and len(self.history) == self.config.lookback:
            if matched is not None:
                target = matched
                if self.config.reverse_signal:
                    target = 1 - target
                if not self.config.allowed_long_instrument_ids or self.config.instrument_ids[target] in self.config.allowed_long_instrument_ids:
                    self.open_pair(target, prices, now, (self.config.order_fraction, self.config.order_fraction))
        if scores is not None:
            self.history.append(scores)

    def open_pair(self, buy_index, prices, now, fractions):
        self.phase, self.buy_index, self.started_at = 'opening', buy_index, now
        self.current_episode_orders = set()
        for i, instrument in enumerate(self.instruments):
            if self.phase != 'opening':
                break
            side = OrderSide.BUY if i == buy_index else OrderSide.SELL
            tick = float(instrument.price_increment)
            price = instrument.make_price(prices[i] - tick if side == OrderSide.BUY else prices[i] + tick)
            try:
                for pending in reserved_opening_orders(self.cache):
                    pending_instrument = self.cache.instrument(pending.instrument_id)
                    if pending_instrument is None or pending_instrument.is_inverse:
                        raise OrderSizingError(OrderSizingErrorCode.INVALID_EXPOSURE_LIMIT,
                            'reserved opening order instrument is unavailable or inverse')
                ids = list(self.config.instrument_ids)
                ids.extend(p.instrument_id for p in self.cache.positions_open()
                           if p.instrument_id.venue == ids[0].venue and p.instrument_id not in ids)
                snapshot = account_exposure_snapshot(self.portfolio, self.cache, ids)
                d = capital_fraction_decision(initial_capital=self.config.initial_capital,
                    leverage=self.config.leverage, order_fraction=fractions[i],
                    max_total_exposure_fraction=self.config.max_total_exposure_fraction,
                    max_equivalent_leverage=self.config.max_equivalent_leverage,
                    current_equity=snapshot.current_equity, current_gross_exposure=snapshot.current_gross_exposure,
                    reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                    price=float(price), contract_multiplier=float(instrument.multiplier))
                qty = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda q: instrument.make_qty(q, round_down=True))
                minimum = validate_order_minimums(quantity=float(qty), price=float(price), contract_multiplier=float(instrument.multiplier),
                    min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                    min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None)
            except OrderSizingError as error:
                emit_order_sizing_rejection(strategy_slug=self.slug, instrument_id=str(instrument.id), error=error)
                self.exit_pair()
                return
            emit_order_sizing_approved(strategy_slug=self.slug, instrument_id=str(instrument.id), context={'target_notional': d.target_notional, 'actual_notional': minimum.actual_notional, 'quantity': float(qty)})
            order = self.order_factory.limit(instrument_id=instrument.id, order_side=side, quantity=qty, price=price, post_only=True)
            self.orders[str(order.client_order_id)] = ('entry', i)
            self.current_episode_orders.add(str(order.client_order_id))
            self.targets[i] = float(qty)
            self.submit_order(order)

    def exit_pair(self):
        self.phase = 'exiting'
        if self.draining:
            return
        self.draining = True
        try:
            active = self.active()
            for order in active:
                key = str(order.client_order_id)
                if key not in self.orders:
                    self.fault = self.uncertain = True
                    continue
                if self.orders[key][0] == 'entry' and key not in self.cancel_wait:
                    self.cancel_wait.add(key)
                    self.cancel_order(order)
            if self.uncertain:
                return
            if self.cancel_wait or any(self.orders.get(str(o.client_order_id), (None,))[0] == 'entry' for o in self.active()):
                return
            for i, instrument in enumerate(self.instruments):
                positions = self.positions(i)
                if len(positions) > 1:
                    self.fault = True
                    continue
                if not positions or any(self.orders.get(str(o.client_order_id)) == ('exit', i) for o in self.active()):
                    continue
                position = positions[0]
                qty = position.quantity
                side = OrderSide.SELL if position.is_long else OrderSide.BUY
                order = self.order_factory.market(instrument_id=instrument.id, order_side=side, quantity=qty, reduce_only=True)
                self.orders[str(order.client_order_id)] = ('exit', i)
                self.current_episode_orders.add(str(order.client_order_id))
                self.submit_order(order, position_id=position.id)
            if not self.active() and not any(self.positions(i) for i in range(2)):
                self.phase = 'flat'
        finally:
            self.draining = False

    def on_order_filled(self, event):
        key = str(event.client_order_id)
        if key not in self.orders:
            self.fault = self.uncertain = True
            self.exit_pair()
        elif key not in self.current_episode_orders:
            self.fault = True
            self.exit_pair()
        else:
            order = self.cache.order(event.client_order_id)
            try:
                filled, quantity = float(order.filled_qty), float(order.quantity)
                valid = isfinite(filled) and isfinite(quantity) and 0 < filled <= quantity
            except (AttributeError, TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                self.fault = self.uncertain = True
                self.exit_pair()
                return
            if self.orders[key][0] == 'entry':
                if self.phase == 'exiting' and key in self.cancel_wait:
                    self.exit_pair()
                elif self.phase != 'opening':
                    self.fault = True
                    self.exit_pair()
                elif filled < quantity:
                    self.exit_pair()
            elif self.phase == 'exiting':
                self.exit_pair()
            else:
                self.fault = self.uncertain = True
                self.exit_pair()

    def on_order_canceled(self, event):
        key = str(event.client_order_id)
        if key not in self.orders:
            self.fault = self.uncertain = True
            self.exit_pair()
            return
        self.cancel_wait.discard(key)
        self.exit_pair()

    def on_order_rejected(self, event):
        key = str(event.client_order_id)
        if key not in self.orders:
            self.fault = self.uncertain = True
            self.exit_pair()
            return
        order = self.cache.order(event.client_order_id)
        if (key in self.current_episode_orders and self.orders[key][0] == 'entry'
                and self.phase in ('opening', 'exiting')
                and getattr(event, 'due_post_only', False)
                and order is not None and order.is_closed and float(order.filled_qty) == 0):
            self.cancel_wait.discard(key)
            self.exit_pair()
            return
        self.fault = True
        self.cancel_wait.discard(key)
        self.exit_pair()

    on_order_denied = on_order_rejected
    on_order_expired = on_order_rejected
    def on_order_cancel_rejected(self, event):
        # A full cached fill with no remaining working order resolves this race.
        key = str(event.client_order_id)
        order = self.cache.order(event.client_order_id)
        if (key in self.orders and order is not None and order.is_closed and float(order.filled_qty) == float(order.quantity)
                and not any(str(item.client_order_id) == key for item in self.active())):
            self.cancel_wait.discard(key)
            self.exit_pair()
            return
        # Other cancellation failures have unknown effect and block replacement.
        self.fault = self.uncertain = True
        self.exit_pair()

    def on_stop(self):
        self.fault = True
        self.exit_pair()
        for bar in self.config.bar_types:
            self.unsubscribe_bars(bar)
