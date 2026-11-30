"""Portable Research contract for the Bollinger momentum strategy."""

from __future__ import annotations

from statistics import mean, pstdev
from typing import Mapping, Sequence


def generate_positions(closes: Sequence[float], config: Mapping[str, object]) -> list[int]:
    period = int(config.get("bollinger_period", config.get("slow", 20)))
    width = float(config.get("bollinger_k", 2.0))
    allow_short = bool(config.get("allow_short", True))
    if period < 2 or width <= 0:
        raise ValueError("bollinger_period must be >= 2 and bollinger_k must be positive")
    output = [0] * len(closes); position = 0
    for index in range(period, len(closes)):
        window = closes[index - period:index]; center = mean(window); deviation = pstdev(window)
        upper = center + width * deviation; lower = center - width * deviation; price = closes[index]
        if price > upper: position = 1
        elif price < lower: position = -1 if allow_short else 0
        elif (position > 0 and price < center) or (position < 0 and price > center): position = 0
        output[index] = position
    return output
