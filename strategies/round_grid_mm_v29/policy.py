"""Original logarithmic grid, volatility and source-owned TP bookkeeping."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from math import ceil, exp, floor, isfinite, log, log1p, sqrt

NS_PER_MINUTE = 60_000_000_000
TP_VOL_WINDOW_RETURNS = 360
TP_VOL_MIN_RETURNS = 120

GRID_BID = "grid_bid"
GRID_ASK = "grid_ask"
TP_BID = "tp_bid"
TP_ASK = "tp_ask"


@dataclass
class TpLot:
    target_price: float
    source_price: float
    quantity: Decimal


TpKey = tuple[str, float, float]


class TpBook:
    """Source-owned TP obligations, one resting order per captured target."""

    def __init__(self) -> None:
        self._lots: dict[str, list[TpLot]] = {TP_BID: [], TP_ASK: []}

    def add(
        self,
        kind: str,
        target_price: float,
        source_price: float,
        quantity: Decimal | float,
    ) -> None:
        exact = quantity if isinstance(quantity, Decimal) else Decimal(str(quantity))
        if exact <= 0:
            return
        for lot in self._lots[kind]:
            if lot.target_price == target_price and lot.source_price == source_price:
                lot.quantity += exact
                return
        self._lots[kind].append(TpLot(target_price, source_price, exact))

    def find(self, kind: str, target_price: float, source_price: float) -> TpLot | None:
        return next(
            (
                lot
                for lot in self._lots[kind]
                if lot.target_price == target_price and lot.source_price == source_price
            ),
            None,
        )

    def quantity_for(self, key: TpKey) -> Decimal:
        kind, target_price, source_price = key
        lot = self.find(kind, target_price, source_price)
        return lot.quantity if lot is not None else Decimal(0)

    def keys(self) -> tuple[TpKey, ...]:
        return tuple(
            (kind, lot.target_price, lot.source_price)
            for kind, lots in self._lots.items()
            for lot in lots
        )

    def consume_key(self, key: TpKey, quantity: Decimal | float) -> None:
        kind, target_price, source_price = key
        lot = self.find(kind, target_price, source_price)
        if lot is None:
            return
        consumed = quantity if isinstance(quantity, Decimal) else Decimal(str(quantity))
        lot.quantity -= min(lot.quantity, consumed)
        if lot.quantity == 0:
            self._lots[kind].remove(lot)

    def contains_source(self, kind: str, source_price: float) -> bool:
        return any(lot.source_price == source_price for lot in self._lots[kind])

    def lots(self, kind: str) -> tuple[TpLot, ...]:
        return tuple(self._lots[kind])


def directional_notional_caps(
    capital_basis: float,
    *,
    grid_long_multiple: float,
    grid_short_multiple: float,
    total_long_multiple: float,
    total_short_multiple: float,
) -> tuple[float, float, float, float]:
    if not isfinite(capital_basis) or capital_basis <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        capital_basis * grid_long_multiple,
        capital_basis * grid_short_multiple,
        capital_basis * total_long_multiple,
        capital_basis * total_short_multiple,
    )


def _quantize_price(value: float, increment: float, *, round_up: bool) -> float:
    ticks = ceil(value / increment) if round_up else floor(value / increment)
    return float(Decimal(ticks) * Decimal(str(increment)))


def log_grid_targets(
    *,
    best_bid: float,
    best_ask: float,
    price_increment: float,
    step_bps: float,
    count: int,
    blocked_bid_sources: set[float],
    blocked_ask_sources: set[float],
    existing_bid_sources: set[float],
    existing_ask_sources: set[float],
) -> tuple[list[float], list[float]]:
    """Return V32's globally anchored geometric levels nearest each BBO."""
    step_log = log1p(step_bps / 10_000.0)

    def price_for_level(level: int, *, round_up: bool) -> float:
        return _quantize_price(exp(level * step_log), price_increment, round_up=round_up)

    bid_level = floor(log(best_bid + price_increment) / step_log)
    bids: list[float] = []
    previous = float("inf")
    attempts = 0
    while len(bids) < count and attempts < 10_000:
        price = min(price_for_level(bid_level, round_up=False), best_bid)
        if (
            price > 0.0
            and price < previous
            and (price in existing_bid_sources or price not in blocked_bid_sources)
        ):
            bids.append(price)
            previous = price
        bid_level -= 1
        attempts += 1

    ask_level = ceil(log(max(best_ask - price_increment, price_increment)) / step_log)
    asks: list[float] = []
    previous = 0.0
    attempts = 0
    while len(asks) < count and attempts < 10_000:
        price = max(price_for_level(ask_level, round_up=True), best_ask)
        if price > previous and (price in existing_ask_sources or price not in blocked_ask_sources):
            asks.append(price)
            previous = price
        ask_level += 1
        attempts += 1
    return bids, asks


def one_hour_volatility_bps(returns_1m: deque[float] | list[float]) -> float | None:
    if len(returns_1m) < TP_VOL_MIN_RETURNS:
        return None
    count = float(len(returns_1m))
    mean = sum(returns_1m) / count
    variance = sum((value - mean) ** 2 for value in returns_1m) / count
    return sqrt(variance) * sqrt(60.0) * 10_000.0


def volatility_tp_distance_bps(
    returns_1m: deque[float] | list[float],
    *,
    grid_step_bps: float,
    multiplier: float,
    min_grid_steps: float,
    max_grid_steps: float,
) -> float:
    volatility = one_hour_volatility_bps(returns_1m)
    if volatility is None:
        return grid_step_bps
    return min(
        max(multiplier * volatility, min_grid_steps * grid_step_bps),
        max_grid_steps * grid_step_bps,
    )


def tp_target_price(
    *,
    kind: str,
    fill_price: float,
    distance_bps: float,
    price_increment: float,
) -> float:
    ratio = 1.0 + distance_bps / 10_000.0
    unquantized = fill_price * ratio if kind == TP_ASK else fill_price / ratio
    return _quantize_price(unquantized, price_increment, round_up=kind == TP_ASK)
