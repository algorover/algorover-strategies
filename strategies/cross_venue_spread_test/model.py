"""Decimal signal and matched-base sizing for a two-venue linear-perpetual pair."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
from math import gcd

D = Decimal
ZERO = D('0')
BPS = D('10000')


def number(value):
    result = D(str(value))
    if not result.is_finite():
        raise ValueError('FINITE_NUMBER_REQUIRED')
    return result


@dataclass(frozen=True)
class Rules:
    multiplier: Decimal
    step: Decimal
    minimum_quantity: Decimal = ZERO
    minimum_notional: Decimal = ZERO

    def __post_init__(self):
        if (not all(v.is_finite() for v in (self.multiplier, self.step, self.minimum_quantity, self.minimum_notional))
                or min(self.multiplier, self.step) <= 0
                or min(self.minimum_quantity, self.minimum_notional) < 0):
            raise ValueError('INVALID_INSTRUMENT_RULES')


def common_base_step(first, second):
    """LCM in base currency, including non-power-of-ten contract quantity steps."""
    scale = D(10) ** max(0, -first.as_tuple().exponent, -second.as_tuple().exponent)
    a, b = int(first * scale), int(second * scale)
    return D(a * b // gcd(a, b)) / scale


def matched_quantities(budgets, prices, rules):
    if len(budgets) != 2 or len(prices) != 2 or len(rules) != 2:
        raise ValueError('TWO_LEGS_REQUIRED')
    if any(not n.is_finite() or n <= 0 for n in (*budgets, *prices)):
        raise ValueError('POSITIVE_BUDGET_AND_PRICE_REQUIRED')
    step = common_base_step(*(r.multiplier * r.step for r in rules))
    raw_base = min(budget / price for budget, price in zip(budgets, prices))
    base = (raw_base / step).to_integral_value(rounding=ROUND_FLOOR) * step
    return tuple(base / r.multiplier for r in rules)


def signed_spread(prices):
    if len(prices) != 2 or any(not p.is_finite() or p <= 0 for p in prices):
        raise ValueError('TWO_POSITIVE_PRICES_REQUIRED')
    return (prices[1] - prices[0]) / ((prices[0] + prices[1]) / 2) * BPS


def entry_signal(prices, taker_fees, entry_bps, slippage_bps, minimum_edge_bps):
    spread = signed_spread(prices)
    # Two opens and two closes. Maker fees do not price these market orders.
    cost = 2 * sum((max(ZERO, fee) for fee in taker_fees), ZERO) * BPS + slippage_bps
    if abs(spread) < max(entry_bps, cost + minimum_edge_bps):
        return None
    return (0 if spread > 0 else 1), abs(spread)


def exit_signal(prices, buy_index, entry_spread, age_seconds, exit_bps, stop_widen_bps, max_hold_seconds):
    oriented = signed_spread(prices) * (1 if buy_index == 0 else -1)
    if oriented <= exit_bps:
        return 'SPREAD_CONVERGED'
    if oriented >= entry_spread + stop_widen_bps:
        return 'SPREAD_WIDENED'
    if age_seconds >= max_hold_seconds:
        return 'MAX_HOLD_TIME'
    return None
