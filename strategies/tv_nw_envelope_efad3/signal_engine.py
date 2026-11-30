from __future__ import annotations

import math
from collections import deque


def nw_kernel(values: list[float], h: int, alpha: float, x0: int) -> float:
    weights = 0.0
    weighted = 0.0
    for i in range(h + 1):
        weight = (1.0 + ((x0 - i) ** 2) / (2.0 * alpha * h * h)) ** (-alpha)
        weights += weight
        weighted += weight * values[i]
    return weighted / weights


class NwEnvelopeEngine:
    def __init__(self, lookback: int, weighting: float, start_bar: int, atr_length: int) -> None:
        self.lookback = lookback
        self.weighting = weighting
        self.start_bar = start_bar
        self.atr_length = atr_length
        self._log_closes: deque[float] = deque(maxlen=lookback + 1)
        self._log_highs: deque[float] = deque(maxlen=lookback + 1)
        self._log_lows: deque[float] = deque(maxlen=lookback + 1)
        self._prev_close_log: float | None = None
        self._atr: float | None = None
        self._tr_seed: list[float] = []
        self.env_close: float | None = None
        self.env_high: float | None = None
        self.env_low: float | None = None
        self.prev_env_high: float | None = None
        self.prev_env_low: float | None = None
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, bool, bool]:
        lc, lh, ll = math.log(close), math.log(high), math.log(low)
        self._log_closes.appendleft(lc)
        self._log_highs.appendleft(lh)
        self._log_lows.appendleft(ll)
        if len(self._log_closes) <= self.lookback:
            self.prev_close = close
            return False, False, False, False
        c_vals = list(self._log_closes)[: self.lookback + 1]
        h_vals = list(self._log_highs)[: self.lookback + 1]
        l_vals = list(self._log_lows)[: self.lookback + 1]
        self.prev_env_high = self.env_high
        self.prev_env_low = self.env_low
        self.env_close = math.exp(nw_kernel(c_vals, self.lookback, self.weighting, self.start_bar))
        self.env_high = math.exp(nw_kernel(h_vals, self.lookback, self.weighting, self.start_bar))
        self.env_low = math.exp(nw_kernel(l_vals, self.lookback, self.weighting, self.start_bar))
        tr = lh - ll if self._prev_close_log is None else max(lh - ll, abs(lh - self._prev_close_log), abs(ll - self._prev_close_log))
        self._prev_close_log = lc
        if self._atr is None:
            self._tr_seed.append(tr)
            if len(self._tr_seed) < self.atr_length:
                self.prev_close = close
                return False, False, False, False
            self._atr = sum(self._tr_seed) / self.atr_length
        else:
            self._atr = (self._atr * (self.atr_length - 1) + tr) / self.atr_length
        long_entry = (
            self.prev_close is not None
            and self.prev_env_low is not None
            and self.env_low is not None
            and self.prev_close <= self.prev_env_low
            and close > self.env_low
        )
        short_entry = (
            self.prev_close is not None
            and self.prev_env_high is not None
            and self.env_high is not None
            and self.prev_close >= self.prev_env_high
            and close < self.env_high
        )
        exit_long = (
            self.prev_env_high is not None
            and self.env_high is not None
            and self.prev_close <= self.prev_env_high
            and close > self.env_high
        )
        exit_short = (
            self.prev_env_low is not None
            and self.env_low is not None
            and self.prev_close >= self.prev_env_low
            and close < self.env_low
        )
        self.prev_close = close
        return long_entry, short_entry, exit_long, exit_short
