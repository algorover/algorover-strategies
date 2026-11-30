from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyOrderPlan:
    index: int
    price: float
    quote_notional: float


def safety_order_deviation(price_deviation: float, step_scale: float, index: int) -> float:
    return price_deviation * (step_scale ** (index - 1))


def safety_order_price(
    *,
    index: int,
    last_price: float,
    price_deviation: float,
    step_scale: float,
    is_long: bool,
) -> float:
    dev = safety_order_deviation(price_deviation, step_scale, index)
    if is_long:
        return last_price * (1.0 - dev)
    return last_price * (1.0 + dev)


def safety_order_quote(safe_order: float, volume_scale: float, index: int) -> float:
    return safe_order * (volume_scale ** (index - 1))


def plan_safety_orders(
    *,
    bo_level: float,
    safe_order: float,
    price_deviation: float,
    volume_scale: float,
    step_scale: float,
    max_safe_order: int,
    is_long: bool,
) -> list[SafetyOrderPlan]:
    levels: list[SafetyOrderPlan] = []
    last = bo_level
    for index in range(1, max_safe_order + 1):
        last = safety_order_price(
            index=index,
            last_price=last,
            price_deviation=price_deviation,
            step_scale=step_scale,
            is_long=is_long,
        )
        levels.append(
            SafetyOrderPlan(
                index=index,
                price=last,
                quote_notional=safety_order_quote(safe_order, volume_scale, index),
            ),
        )
    return levels


def max_price_deviation(price_deviation: float, step_scale: float, max_safe_order: int) -> float:
    total = 0.0
    for index in range(1, max_safe_order + 1):
        total += safety_order_deviation(price_deviation, step_scale, index)
    return total


def base_order_quote(base_order: float, order_size_type: str, equity: float) -> float:
    if order_size_type == "Fixed":
        return base_order
    return base_order / 100.0 * equity


def safe_order_quote_size(safe_order: float, order_size_type: str, equity: float) -> float:
    if order_size_type == "Fixed":
        return safe_order
    return safe_order / 100.0 * equity


def take_profit_level(
    *,
    take_profit: float,
    take_profit_type: str,
    position_avg: float,
    bo_level: float,
    is_long: bool,
) -> float:
    factor = (1.0 + take_profit) if is_long else (1.0 - take_profit)
    if take_profit_type == "% from total volume":
        return position_avg * factor
    return bo_level * factor


def stop_level_from_bo(bo_level: float, stop_loss: float, is_long: bool) -> float:
    factor = (1.0 - stop_loss) if is_long else (1.0 + stop_loss)
    return bo_level * factor


def trailing_stop_from_extremum(ttp_extremum: float, ttp: float, is_long: bool) -> float:
    factor = (1.0 - ttp) if is_long else (1.0 + ttp)
    return ttp_extremum * factor


def stop_loss_enabled(stop_loss: float, max_dev: float) -> bool:
    return stop_loss > max_dev and stop_loss > 0.0


def quantity_from_quote(quote: float, price: float, multiplier: float) -> float:
    if price <= 0.0 or multiplier <= 0.0:
        return 0.0
    return quote / (price * multiplier)
