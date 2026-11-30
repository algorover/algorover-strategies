"""Two-venue spread entry and fail-closed paired execution for offline testing.

The present product Live runtime rejects multiple venues. This package does not
bypass that restriction or claim a multi-account engine hard-gate certification.
"""
from dataclasses import dataclass, field
from decimal import Decimal

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_equity, account_exposure_snapshot
from algorover_backtest_core.order_sizing import capital_fraction_decision, validate_order_minimums, order_quantity_invalid_error, OrderSizingError
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection, emit_runtime_event, encode_runtime_event,
)
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.trading.strategy import Strategy

from .model import D, ZERO, Rules, number, entry_signal, exit_signal, matched_quantities


class CrossVenueSpreadTestConfig(ManagedStrategyConfig, frozen=True):
    instrument_ids: tuple[InstrumentId, InstrumentId]
    bar_types: tuple[BarType, BarType]
    minimum_account_balance: float = 100.0
    entry_spread_bps: float = 30.0
    exit_spread_bps: float = 5.0
    stop_widen_bps: float = 30.0
    round_trip_slippage_bps: float = 4.0
    minimum_net_edge_bps: float = 2.0
    max_hold_seconds: int = 180
    order_timeout_seconds: int = 60
    max_bar_age_seconds: int = 60
    max_drawdown_fraction: float = 0.05
    cooldown_seconds: int = 60


@dataclass
class TrackedOrder:
    order: object
    index: int
    reducing: bool
    filled: Decimal = ZERO
    fill_ids: set[str] = field(default_factory=set)
    terminal: bool = False
    cancel_requested: bool = False
    submitted: bool = False


class CrossVenueSpreadTest(Strategy):
    slug = 'cross-venue-spread-test'

    def __init__(self, config: CrossVenueSpreadTestConfig):
        super().__init__(config)
        self.instruments, self.rules = [], []
        self.bars, self.orders = {}, {}
        self.peaks = [number(config.initial_capital) / 2] * 2
        self.phase = 'flat'
        self.buy_index = None
        self.entry_spread = ZERO
        self.opened_at = None
        self.exit_reason = None
        self.halted = False
        self.uncertain = False
        self.last_decision = None
        self.next_entry = 0
        self.started = False

    def event(self, event, **context):
        emit_runtime_event(encode_runtime_event(event=event, level='INFO', stage='risk_preflight',
                           strategy_slug=self.slug, context=context))

    def on_start(self):
        c = self.config
        ids = c.instrument_ids
        if len(ids) != 2 or len(c.bar_types) != 2 or len({str(i.venue) for i in ids}) != 2:
            raise ValueError('EXACTLY_TWO_DIFFERENT_VENUES_REQUIRED')
        if c.oms_type != 'NETTING':
            raise ValueError('NETTING_REQUIRED')
        if number(c.initial_capital) / 2 < number(c.minimum_account_balance):
            raise ValueError('PER_ACCOUNT_CAPITAL_BELOW_MINIMUM')
        if (not ZERO <= number(c.exit_spread_bps) < number(c.entry_spread_bps)
                or number(c.stop_widen_bps) <= 0
                or min(number(c.round_trip_slippage_bps), number(c.minimum_net_edge_bps), number(c.minimum_account_balance)) < 0
                or not ZERO < number(c.max_drawdown_fraction) < 1
                or min(c.max_hold_seconds, c.order_timeout_seconds, c.cooldown_seconds) < 60
                or c.max_bar_age_seconds < 1):
            raise ValueError('INVALID_RISK_CONFIGURATION')
        if self.cache.positions_open() or self.cache.orders_open() or self.cache.orders_inflight():
            raise ValueError('INDEPENDENT_FLAT_ACCOUNTS_REQUIRED')
        for ident, bar in zip(ids, c.bar_types):
            # Runtime 在不推送 K 线的交易所把 EXTERNAL 改成 INTERNAL 聚合，周期与价格类型不变。
            if str(bar) not in (f'{ident}-1-MINUTE-LAST-EXTERNAL', f'{ident}-1-MINUTE-LAST-INTERNAL'):
                raise ValueError('ONE_MINUTE_BAR_REQUIRED')
            instrument = self.cache.instrument(ident)
            if (instrument is None or instrument.is_inverse or str(instrument.quote_currency) != 'USDT'
                    or str(instrument.get_settlement_currency()) != 'USDT'):
                raise ValueError('LINEAR_USDT_INSTRUMENT_REQUIRED')
            self.instruments.append(instrument)
            self.rules.append(Rules(number(instrument.multiplier), number(instrument.size_increment),
                number(instrument.min_quantity) if instrument.min_quantity is not None else ZERO,
                number(instrument.min_notional.as_decimal()) if instrument.min_notional is not None else ZERO))
        if len({str(i.base_currency) for i in self.instruments}) != 1:
            raise ValueError('SAME_BASE_ASSET_REQUIRED')
        for bar in c.bar_types:
            self.subscribe_bars(bar)
        self.started = True

    def positions(self, index):
        result = self.cache.positions_open(instrument_id=self.config.instrument_ids[index])
        if len(result) > 1:
            raise ValueError('NETTING_SINGLE_POSITION_REQUIRED')
        return result

    def pending(self):
        return [item for item in self.orders.values() if not item.terminal]

    def settle(self):
        for item in self.pending():
            if not item.submitted:
                continue
            actual = self.cache.order(item.order.client_order_id)
            if actual is not None and actual.is_closed and number(actual.filled_qty) == item.filled:
                item.terminal = True
                if not item.reducing and item.filled != number(item.order.quantity):
                    self.abort('INCOMPLETE_PAIR')
        if self.phase == 'opening' and not self.pending():
            positions = [self.positions(i) for i in range(2)]
            if all(positions):
                quantities = [number(p[0].quantity) * r.multiplier for p, r in zip(positions, self.rules)]
                directions = [p[0].is_long for p in positions]
                if quantities[0] != quantities[1] or directions[self.buy_index] is not True or directions[1-self.buy_index] is not False:
                    self.abort('UNMATCHED_PAIR')
                else:
                    self.phase = 'holding'
            else:
                self.abort('INCOMPLETE_PAIR')
        if self.phase == 'exiting' and not self.pending() and not any(self.positions(i) for i in range(2)):
            self.phase = 'flat'
            self.exit_reason = None
            self.next_entry = self.clock.timestamp_ns() // 1_000_000_000 + self.config.cooldown_seconds
            self.event('cycle.closed', halted=self.halted)

    def cancel_openings(self):
        for item in self.pending():
            if item.submitted and not item.reducing and not item.cancel_requested:
                actual = self.cache.order(item.order.client_order_id)
                if actual is not None and not actual.is_closed:
                    item.cancel_requested = True
                    self.cancel_order(actual)

    def abort(self, reason):
        self.halted = True
        self.request_exit(reason)

    def request_exit(self, reason):
        if self.exit_reason is None:
            self.event('risk.triggered', reason=reason)
            self.exit_reason = reason
        self.phase = 'exiting'
        self.cancel_openings()

    def account_checks(self):
        available = True
        for index, ident in enumerate(self.config.instrument_ids):
            try:
                equity = number(account_equity(self.portfolio, currency='USDT', venue=ident.venue))
            except (AttributeError, TypeError, ValueError, ArithmeticError, KeyError):
                available = False
                continue
            self.peaks[index] = max(self.peaks[index], equity)
            if equity <= self.peaks[index] * (1 - number(self.config.max_drawdown_fraction)):
                self.abort('ACCOUNT_MAX_DRAWDOWN')
            if equity < number(self.config.minimum_account_balance):
                available = False
        return available

    def on_bar(self, bar):
        if not self.started or bar.bar_type not in self.config.bar_types:
            return
        index = self.config.bar_types.index(bar.bar_type)
        now_ns = self.clock.timestamp_ns()
        if not 0 <= now_ns - bar.ts_event <= self.config.max_bar_age_seconds * 1_000_000_000:
            return
        if index in self.bars and bar.ts_event <= self.bars[index].ts_event:
            return
        if number(bar.close) <= 0:
            return
        self.bars[index] = bar
        self.settle()
        now = int(now_ns // 1_000_000_000)
        if self.uncertain:
            return
        for item in self.pending():
            if item.submitted and now - item.order.ts_init / 1e9 >= self.config.order_timeout_seconds:
                if item.reducing:
                    self.uncertain = True
                    self.event('reconciliation.required', reason='EXIT_TIMEOUT')
                else:
                    self.abort('ENTRY_TIMEOUT')
        available = self.account_checks()
        if self.phase == 'flat' and self.cache.positions_open():
            self.uncertain = True
            self.event('reconciliation.required', reason='UNEXPECTED_EXISTING_POSITION')
        if self.opened_at is not None and self.phase in ('opening', 'holding') and now - self.opened_at >= self.config.max_hold_seconds:
            self.request_exit('MAX_HOLD_TIME')
        if self.phase == 'exiting':
            self.close_actual()
            return
        if self.pending() or self.uncertain or len(self.bars) != 2:
            return
        if self.bars[0].ts_event != self.bars[1].ts_event or bar.ts_event == self.last_decision:
            return
        self.last_decision = bar.ts_event
        prices = tuple(number(self.bars[i].close) for i in range(2))
        if self.phase == 'holding':
            reason = exit_signal(prices, self.buy_index, self.entry_spread, now-self.opened_at,
                number(self.config.exit_spread_bps), number(self.config.stop_widen_bps), self.config.max_hold_seconds)
            if reason:
                if reason == 'SPREAD_WIDENED':self.abort(reason)
                else:self.request_exit(reason)
                self.close_actual()
        elif not self.halted and available and now >= self.next_entry:
            signal = entry_signal(prices, tuple(number(i.taker_fee) for i in self.instruments),
                number(self.config.entry_spread_bps), number(self.config.round_trip_slippage_bps), number(self.config.minimum_net_edge_bps))
            if signal is not None:
                self.open_pair(prices, signal, now)

    def open_pair(self, prices, signal, now):
        c = self.config
        decisions = []
        try:
            for index, ident in enumerate(c.instrument_ids):
                # Read the venue's own equity and selected positions. Current
                # core conservatively counts pending orders from BOTH venues;
                # this is a preflight, not a claimed multi-account Runtime gate.
                snapshot = account_exposure_snapshot(self.portfolio, self.cache, [ident])
                decisions.append(capital_fraction_decision(
                    initial_capital=c.initial_capital/2, leverage=c.leverage, order_fraction=c.order_fraction,
                    max_total_exposure_fraction=c.max_total_exposure_fraction, max_equivalent_leverage=c.max_equivalent_leverage,
                    current_equity=snapshot.current_equity, current_gross_exposure=snapshot.current_gross_exposure,
                    reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                    price=float(prices[index]), contract_multiplier=float(self.rules[index].multiplier)))
            quantities = matched_quantities(tuple(number(d.target_notional) for d in decisions), prices, self.rules)
            native = []
            for index, quantity in enumerate(quantities):
                rule = self.rules[index]
                validate_order_minimums(quantity=float(quantity),price=float(prices[index]),contract_multiplier=float(rule.multiplier),
                    min_quantity=float(rule.minimum_quantity) or None,min_notional=float(rule.minimum_notional) or None)
                native.append(self.quantity(index, quantity))
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=self.slug,instrument_id=str(c.instrument_ids[index]),error=error)
            self.halted = True
            return
        self.buy_index, self.entry_spread = signal
        self.phase, self.opened_at = 'opening', now
        # Register BOTH orders before sending either; a synchronous rejection or
        # fill of the first cannot make the pair look complete.
        batch = []
        for index, quantity in enumerate(native):
            emit_order_sizing_approved(strategy_slug=self.slug,instrument_id=str(c.instrument_ids[index]),context={
                'initial_capital':c.initial_capital/2,'leverage':c.leverage,'order_fraction':c.order_fraction,
                'target_notional':decisions[index].target_notional,'quantity':float(quantity),
                'actual_notional':float(number(quantity)*prices[index]*self.rules[index].multiplier),
                'contract_multiplier':float(self.rules[index].multiplier)})
            batch.append(self.track(index, index == self.buy_index, quantity, False))
        for item in batch:
            if self.phase != 'opening' or self.uncertain:
                item.terminal = True  # This leg was never submitted.
                continue
            item.submitted = True
            self.submit_order(item.order)

    def quantity(self, index, quantity):
        precision = int(self.instruments[index].size_precision)
        rounded = quantity.quantize(D(1).scaleb(-precision))
        if rounded != quantity:
            raise order_quantity_invalid_error(raw_quantity=float(quantity))
        try:
            native = Quantity.from_decimal(rounded)
        except (TypeError, ValueError) as error:
            raise order_quantity_invalid_error(raw_quantity=float(quantity)) from error
        if number(native) != quantity:
            raise order_quantity_invalid_error(raw_quantity=float(quantity))
        return native

    def track(self, index, buy, quantity, reducing):
        order = self.order_factory.market(self.config.instrument_ids[index],OrderSide.BUY if buy else OrderSide.SELL,
            quantity,time_in_force=TimeInForce.GTC,reduce_only=reducing)
        tracked = TrackedOrder(order,index,reducing)
        self.orders[str(order.client_order_id)] = tracked
        return tracked

    def close_actual(self):
        if self.pending() or self.uncertain:
            return
        for index in range(2):
            positions = self.positions(index)
            if not positions:
                continue
            position = positions[0]
            try:
                quantity = self.quantity(index, number(position.quantity))
            except OrderSizingError as error:
                emit_order_sizing_rejection(strategy_slug=self.slug, instrument_id=str(self.config.instrument_ids[index]), error=error)
                self.uncertain = True
                return
            item = self.track(index, not position.is_long, quantity, True)
            item.submitted = True
            self.submit_order(item.order,position_id=position.id)

    def on_order_filled(self, event):
        item = self.orders.get(str(event.client_order_id))
        if item is None or event.instrument_id != self.config.instrument_ids[item.index]:
            return
        key = str(event.trade_id)
        if key in item.fill_ids:
            return
        quantity = number(event.last_qty)
        if quantity <= 0 or item.filled + quantity > number(item.order.quantity):
            self.uncertain = True
            self.event('reconciliation.required',reason='INVALID_FILL')
            return
        item.fill_ids.add(key)
        item.filled += quantity
        if item.terminal:
            self.uncertain = True
            self.event('reconciliation.required',reason='LATE_FILL_AFTER_TERMINAL')
        elif not item.reducing and item.filled != number(item.order.quantity):
            self.abort('PARTIAL_ENTRY_FILL')

    def terminal_event(self, event, failed=False):
        item = self.orders.get(str(event.client_order_id))
        if item is None:
            return
        if item.reducing and failed:
            self.uncertain = True
            self.event('reconciliation.required',reason='EXIT_REJECTED')
        elif not item.reducing:
            self.abort('ENTRY_TERMINATED')
        # Native terminal + filled_qty agreement is required before flattening.

    def on_order_rejected(self, event):self.terminal_event(event,True)
    def on_order_denied(self, event):self.terminal_event(event,True)
    def on_order_canceled(self, event):self.terminal_event(event)
    def on_order_expired(self, event):self.terminal_event(event)

    def on_order_cancel_rejected(self, event):
        if str(event.client_order_id) in self.orders:
            self.uncertain = True
            self.event('reconciliation.required',reason='CANCEL_REJECTED')

    def on_stop(self):
        if not self.started:
            return
        self.started = False
        for ident, bar in zip(self.config.instrument_ids,self.config.bar_types):
            self.unsubscribe_bars(bar)
            self.cancel_all_orders(ident)
            self.close_all_positions(ident,reduce_only=True)
        self.event('strategy.stopped',reconciliation_required=True)
