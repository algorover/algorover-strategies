"""Small fill-authoritative NETTING test model, without native dependencies.

Copied identically into each independently installable test strategy package.
"""
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_FLOOR

D = Decimal
ZERO = D('0')


def number(value):
    result = D(str(value))
    if not result.is_finite():
        raise ValueError('NON_FINITE_NUMBER')
    return result


@dataclass(frozen=True)
class Rules:
    multiplier: Decimal
    step: Decimal
    minimum_quantity: Decimal = ZERO
    minimum_notional: Decimal = ZERO

    def __post_init__(self):
        values = self.multiplier, self.step, self.minimum_quantity, self.minimum_notional
        if not all(v.is_finite() for v in values) or min(values[:2]) <= 0 or min(values[2:]) < 0:
            raise ValueError('INVALID_INSTRUMENT_RULES')

    def floor(self, quantity):
        return (quantity / self.step).to_integral_value(rounding=ROUND_FLOOR) * self.step

    def quantity(self, notional, price):
        if price <= 0 or notional <= 0:
            raise ValueError('INVALID_ORDER_INPUT')
        return self.floor(notional / (price * self.multiplier))

    def valid(self, quantity, price):
        return (quantity > 0 and price > 0 and quantity >= self.minimum_quantity
                and quantity * price * self.multiplier >= self.minimum_notional
                and self.floor(quantity) == quantity)


@dataclass(frozen=True)
class Frame:
    now: int | Decimal
    bid: Decimal
    ask: Decimal
    equity: Decimal | None

    @property
    def midpoint(self):
        return (self.bid + self.ask) / 2


@dataclass(frozen=True)
class Settings:
    mode: str
    base_notional: Decimal
    interval_seconds: int = 60
    initial_direction: str = 'LONG'
    grid_spacing: Decimal = D('0.0015')
    take_profit_fraction: Decimal = D('0.003')
    stop_loss_fraction: Decimal = D('0.01')
    max_drawdown_fraction: Decimal = D('0.2')
    minimum_account_balance: Decimal = D('100')
    max_hold_seconds: int = 3600
    max_additions: int = 6
    taker_fee: Decimal = D('0.0005')
    estimated_slippage_bps: Decimal = D('5')

    def __post_init__(self):
        if self.mode not in ('grid', 'martingale', 'dca') or self.initial_direction not in ('LONG', 'SHORT'):
            raise ValueError('INVALID_TEST_MODE')
        if self.mode == 'dca' and self.initial_direction != 'LONG':
            raise ValueError('DCA_REQUIRES_LONG')
        if self.interval_seconds < 1 or self.max_hold_seconds < 1 or self.max_additions < 0 or self.base_notional <= 0:
            raise ValueError('INVALID_CONFIGURATION')
        for value in (self.grid_spacing, self.take_profit_fraction, self.stop_loss_fraction, self.max_drawdown_fraction):
            if not value.is_finite() or not ZERO < value < 1:
                raise ValueError('INVALID_FRACTION')
        if (not all(v.is_finite() for v in (self.base_notional, self.minimum_account_balance,
                                           self.taker_fee, self.estimated_slippage_bps))
                or self.minimum_account_balance < 0 or self.estimated_slippage_bps < 0):
            raise ValueError('INVALID_CONFIGURATION')


@dataclass
class OrderPlan:
    key: int
    buy: bool
    quantity: Decimal
    reduce_only: bool
    reason: str
    target_notional: Decimal
    filled: Decimal = ZERO
    fills: set[str] = field(default_factory=set)
    terminal: bool = False


class TestModel:
    """Single net position; one outstanding order; all accounting uses fills."""
    __test__ = False

    def __init__(self, settings, rules, emit=None):
        self.settings, self.rules = settings, rules
        self.emit = emit or (lambda event, **fields: None)
        self.position = self.cost = ZERO
        self.realized = self.fees = self.funding = ZERO
        self.cycle_realized = self.cycle_fees = self.cycle_funding = ZERO
        self.cumulative_open_notional = ZERO
        self.opened_at = None
        self.anchor = None
        self.peak_equity = ZERO
        self.layers_filled = 0
        self.pending = None
        self.orders = {}
        self.sequence = 0
        self.next_decision = 0
        self.exit_reason = None
        self.halted = False
        self.entries_blocked = False
        self.cancel_open_requested = False
        self.frame = None
        self.funding_events = set()

    def net_pnl(self, frame):
        price = frame.bid if self.position > 0 else frame.ask
        slip = self.settings.estimated_slippage_bps / 10000
        price *= (1 - slip) if self.position > 0 else (1 + slip)
        gross = self.position * (price - self.cost) * self.rules.multiplier
        close_fee = abs(self.position) * price * self.rules.multiplier * self.settings.taker_fee
        return self.cycle_realized + gross - self.cycle_fees - close_fee + self.cycle_funding

    def risk_exit(self, frame):
        if frame.equity is not None:
            self.peak_equity = max(self.peak_equity, frame.equity)
        if frame.equity is not None and self.peak_equity > 0 and frame.equity <= self.peak_equity * (1 - self.settings.max_drawdown_fraction):
            self.halted = True
            return 'MAX_DRAWDOWN'
        if not self.position:
            return None
        price = frame.bid if self.position > 0 else frame.ask
        change = (price / self.cost - 1) * (1 if self.position > 0 else -1)
        if change <= -self.settings.stop_loss_fraction:
            self.halted = True
            return 'STOP_LOSS'
        if self.settings.mode == 'martingale':
            profit = self.net_pnl(frame) >= self.cumulative_open_notional * self.settings.take_profit_fraction
        else:
            profit = change >= self.settings.take_profit_fraction
        if profit:
            return 'TAKE_PROFIT'
        if frame.now - self.opened_at >= self.settings.max_hold_seconds:
            return 'MAX_HOLD_TIME'
        return None

    def advance(self, frame):
        if self.frame is not None and frame.now < self.frame.now:
            raise ValueError('TIME_REVERSED')
        self.frame = frame
        reason = self.risk_exit(frame)
        if reason and self.exit_reason is None:
            self.exit_reason = reason
            self.emit('risk.triggered', reason=reason, equity=str(frame.equity),
                      position=str(self.position), average_price=str(self.cost))
        if self.pending is not None:
            if self.exit_reason and not self.pending.reduce_only:
                self.cancel_open_requested = True
            return None
        if frame.now < self.next_decision and self.exit_reason is None:
            return None
        if self.exit_reason:
            if self.position:
                return self.plan(self.position < 0, abs(self.position), True, self.exit_reason)
            self.exit_reason = None
        if self.halted:
            return None
        self.next_decision = frame.now + self.settings.interval_seconds
        if not self.position:
            buy = self.settings.initial_direction == 'LONG'
        elif self.settings.mode == 'grid':
            if frame.midpoint <= self.anchor * (1 - self.settings.grid_spacing):
                buy = True
            elif frame.midpoint >= self.anchor * (1 + self.settings.grid_spacing):
                buy = False
            else:
                return None
        elif self.settings.mode == 'martingale':
            # Explicit test-only layer bound; it does not replace the Runtime gate.
            if self.layers_filled > self.settings.max_additions:
                self.emit('risk.blocked', reason='MAX_ADDITIONS')
                return None
            price = frame.bid if self.position > 0 else frame.ask
            if self.position * (price - self.cost) >= 0:
                return None
            buy = self.position > 0
        else:
            buy = True
        price = frame.ask if buy else frame.bid
        multiplier = D(2) ** self.layers_filled if self.settings.mode == 'martingale' else D(1)
        target = self.settings.base_notional * multiplier
        quantity = self.rules.quantity(target, price)
        reducing = (self.position > 0 and not buy) or (self.position < 0 and buy)
        if reducing:
            # Never reverse in one order; a later cycle may open the other direction.
            quantity = min(quantity, abs(self.position))
        return self.plan(buy, quantity, reducing, 'GRID_REDUCE' if reducing else 'ENTRY', target)

    def plan(self, buy, quantity, reduce_only, reason, target=None):
        price = self.frame.ask if buy else self.frame.bid
        if not reduce_only:
            if self.entries_blocked:
                return None
            if self.frame.equity is None or self.frame.equity < self.settings.minimum_account_balance:
                self.emit('risk.blocked', reason='MINIMUM_ACCOUNT_BALANCE',
                          equity=str(self.frame.equity),
                          minimum_account_balance=str(self.settings.minimum_account_balance))
                return None
        # Instrument minimum checks belong to the shared typed sizing boundary,
        # including zero after flooring. A plan is not an accepted order or fill.
        self.sequence += 1
        plan = OrderPlan(self.sequence, buy, quantity, reduce_only, reason,
                         target if target is not None else quantity * price * self.rules.multiplier)
        self.pending = plan
        self.orders[plan.key] = plan
        return plan

    def fill(self, key, fill_id, quantity, price, fee, now):
        order = self.orders[key]
        if fill_id in order.fills:
            return
        if quantity <= 0 or price <= 0 or quantity > order.quantity - order.filled:
            raise ValueError('INVALID_FILL')
        delta = quantity if order.buy else -quantity
        if order.reduce_only:
            if self.position * delta >= 0 or quantity > abs(self.position):
                raise ValueError('CLOSE_EXCEEDS_POSITION')
            pnl = quantity * (price - self.cost) * self.rules.multiplier * (1 if self.position > 0 else -1)
            self.realized += pnl
            self.cycle_realized += pnl
        else:
            if self.position * delta < 0:
                raise ValueError('UNEXPECTED_POSITION_REVERSAL')
            self.cost = (abs(self.position) * self.cost + quantity * price) / (abs(self.position) + quantity)
            self.cumulative_open_notional += quantity * price * self.rules.multiplier
            if self.opened_at is None:
                self.opened_at = now
        self.position += delta
        self.fees += fee
        self.cycle_fees += fee
        order.filled += quantity
        order.fills.add(fill_id)
        self.anchor = price
        self.emit('order.fill', key=key, quantity=str(quantity), price=str(price), fee=str(fee),
                  position=str(self.position), realized_gross=str(self.realized))
        if order.terminal:
            self.halted = True
            self.emit('reconciliation.required', reason='FILL_AFTER_TERMINAL')

    def terminal(self, key, reason='filled'):
        order = self.orders[key]
        if order.terminal:
            return
        order.terminal = True
        if self.pending is order:
            self.pending = None
        self.cancel_open_requested = False
        self.next_decision = self.frame.now + self.settings.interval_seconds
        if not order.reduce_only and order.filled:
            self.layers_filled += 1
        if self.position == 0:
            if self.cumulative_open_notional:
                self.emit('cycle.closed', reason=order.reason,
                          realized_gross=str(self.cycle_realized), fees=str(self.cycle_fees),
                          funding=str(self.cycle_funding),
                          net=str(self.cycle_realized - self.cycle_fees + self.cycle_funding))
            self.cost = self.cumulative_open_notional = ZERO
            self.cycle_realized = self.cycle_fees = self.cycle_funding = ZERO
            self.layers_filled = 0
            self.opened_at = None
            self.exit_reason = None
        self.emit('order.terminal', key=key, status=reason, filled=str(order.filled))

    def reconcile(self, actual_position):
        if self.pending is None and actual_position != self.position:
            self.halted = True
            self.emit('reconciliation.required', reason='POSITION_LEDGER_MISMATCH',
                      expected=str(self.position), actual=str(actual_position))
            return False
        return True

    def apply_funding(self, event_id, amount):
        if event_id not in self.funding_events:
            self.funding_events.add(event_id)
            self.funding += amount
            self.cycle_funding += amount
