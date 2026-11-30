from __future__ import annotations

from collections import deque
from dataclasses import dataclass


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def pivot_levels(highs: deque[float], lows: deque[float], length: int) -> tuple[float, float]:
    if len(highs) < length or len(lows) < length:
        return 0.0, 0.0
    window_high = max(list(highs)[-length:])
    window_low = min(list(lows)[-length:])
    hpivot = window_high
    lpivot = window_low
    if len(highs) >= length + 1:
        prev_high = max(list(highs)[-length - 1 : -1])
        if abs(window_high - prev_high) > 1e-9:
            hpivot = list(highs)[-2] if len(highs) >= 2 else window_high
    if len(lows) >= length + 1:
        prev_low = min(list(lows)[-length - 1 : -1])
        if abs(window_low - prev_low) > 1e-9:
            lpivot = list(lows)[-2] if len(lows) >= 2 else window_low
    return hpivot, lpivot


def fib_price(hpivot: float, lpivot: float, ratio: float) -> float:
    return (hpivot - lpivot) * ratio + lpivot


FIB_RATIOS = (0.0, 0.21, 0.3, 0.5, 0.62, 0.7, 1.0, 1.27, 2.0, -0.27, -1.0)


@dataclass
class PyramidSignalState:
    """Track Pine timestamp-based crossover signals for fib pyramid entries."""

    last_long: int = 0
    last_short: int = 0
    last_long_signal: int = 0
    last_short_signal: int = 0
    last_long1: int = 0
    last_short1: int = 0
    last_long1_signal: int = 0
    last_short1_signal: int = 0
    last_long2: int = 0
    last_short2: int = 0
    last_long2_signal: int = 0
    last_short2_signal: int = 0
    last_long3: int = 0
    last_short3: int = 0
    last_long3_signal: int = 0
    last_short3_signal: int = 0
    open_long1: float = 0.0
    open_short1: float = 0.0
    open_short2: float = 0.0
    open_short3: float = 0.0
    bar_index: int = 0

    def update(
        self,
        *,
        close: float,
        prev_close: float,
        fibs: tuple[float, ...],
        long_cond: bool,
        short_cond: bool,
        g: bool,
        r: bool,
        open_px: float,
    ) -> dict[str, bool]:
        self.bar_index += 1
        ts = self.bar_index

        # Pine bar-start values for [1] / crossover reads on the same bar.
        prev_last_long = self.last_long
        prev_last_short = self.last_short
        prev_last_long_signal = self.last_long_signal
        prev_last_short_signal = self.last_short_signal
        prev_last_long1 = self.last_long1
        prev_last_short1 = self.last_short1
        prev_last_long1_signal = self.last_long1_signal
        prev_last_short1_signal = self.last_short1_signal
        prev_last_long2 = self.last_long2
        prev_last_short2 = self.last_short2
        prev_last_long2_signal = self.last_long2_signal
        prev_last_short2_signal = self.last_short2_signal
        prev_last_long3 = self.last_long3
        prev_last_short3 = self.last_short3

        if long_cond:
            self.last_long = ts
        if short_cond:
            self.last_short = ts

        long_signal = prev_last_long <= prev_last_short and self.last_long > self.last_short
        short_signal = prev_last_short <= prev_last_long and self.last_short > self.last_long
        if long_signal:
            self.last_long_signal = ts
        if short_signal:
            self.last_short_signal = ts

        long1 = (
            crossed_over(prev_close, fibs[1], close, fibs[1])
            and g
            and prev_last_long_signal > self.last_short_signal
        )
        short1 = (
            crossed_under(prev_close, fibs[5], close, fibs[5])
            and r
            and prev_last_short_signal > self.last_long_signal
        )
        if long1:
            self.last_long1 = ts
            self.open_long1 = open_px
        if short1:
            self.last_short1 = ts
            self.open_short1 = open_px

        long1_signal = long1 and prev_last_long1 <= prev_last_long_signal and ts > self.last_long_signal
        short1_signal = short1 and prev_last_short1 <= prev_last_short_signal and ts > self.last_short_signal
        if long1_signal:
            self.last_long1_signal = ts
        if short1_signal:
            self.last_short1_signal = ts

        long2 = (
            crossed_over(prev_close, fibs[2], close, fibs[2])
            and g
            and prev_last_long1_signal > prev_last_long_signal
            and not long1_signal
            and prev_last_long_signal > self.last_short_signal
        )
        short2 = (
            crossed_under(prev_close, fibs[4], close, fibs[4])
            and r
            and prev_last_short1_signal > prev_last_short_signal
            and not short1_signal
            and prev_last_short_signal > self.last_long_signal
        )
        if long2:
            self.last_long2 = ts
        if short2:
            self.last_short2 = ts
            self.open_short2 = open_px

        long2_signal = (
            long2
            and prev_last_long2 <= prev_last_long1_signal
            and ts > self.last_long1_signal
            and not long1_signal
        )
        short2_signal = (
            short2
            and prev_last_short2 <= prev_last_short1_signal
            and ts > self.last_short1_signal
            and not short1_signal
        )
        if long2_signal:
            self.last_long2_signal = ts
        if short2_signal:
            self.last_short2_signal = ts

        long3 = (
            crossed_over(prev_close, fibs[3], close, fibs[3])
            and g
            and prev_last_long1_signal > prev_last_long_signal
            and not long1_signal
            and prev_last_long_signal > self.last_short_signal
        )
        short3 = (
            crossed_under(prev_close, fibs[3], close, fibs[3])
            and r
            and prev_last_short1_signal > prev_last_short_signal
            and not short1_signal
            and prev_last_short_signal > self.last_long_signal
        )
        if long3:
            self.last_long3 = ts
            self.open_short3 = open_px
        if short3:
            self.last_short3 = ts
            self.open_short3 = open_px

        long3_signal = (
            long3
            and prev_last_long3 <= prev_last_long2_signal
            and ts > self.last_long2_signal
            and not long2_signal
        )
        short3_signal = (
            short3
            and prev_last_short3 <= prev_last_short2_signal
            and ts > self.last_short2_signal
            and not short2_signal
        )
        if long3_signal:
            self.last_long3_signal = ts
        if short3_signal:
            self.last_short3_signal = ts

        return {
            "long_signal": long_signal,
            "short_signal": short_signal,
            "long1_signal": long1_signal,
            "short1_signal": short1_signal,
            "long2_signal": long2_signal,
            "short2_signal": short2_signal,
            "long3_signal": long3_signal,
            "short3_signal": short3_signal,
        }
