from __future__ import annotations
from collections import deque
from dataclasses import dataclass

@dataclass(frozen=True)
class PpoSignals:
    bullish: bool
    bearish: bool
    exit_long: bool
    exit_short: bool

class PpoDivergenceEngine:
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9, smoother: int = 2, lookback: int = 55, long_term: bool = True):
        self.fast, self.slow, self.sig_n, self.smoother, self.lookback, self.long_term = fast, slow, signal, smoother, lookback, long_term
        self._fast = None; self._slow = None
        self._macd_hist: deque[float] = deque(maxlen=smoother)
        self._d_hist: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._osc_mins: deque[tuple[int,float]] = deque(maxlen=6)
        self._osc_maxs: deque[tuple[int,float]] = deque(maxlen=6)
        self._bar = -1

    def _ema(self, prev: float | None, val: float, length: int) -> float:
        if prev is None: return val
        a = 2.0 / (length + 1)
        return a * val + (1 - a) * prev

    def update(self, o: float, h: float, l: float) -> PpoSignals | None:
        self._bar += 1
        self._fast = self._ema(self._fast, o, self.fast)
        self._slow = self._ema(self._slow, o, self.slow)
        if self._fast is None or self._slow is None or self._slow == 0:
            return None
        macd = self._fast - self._slow
        macd2 = (macd / self._slow) * 100.0
        self._macd_hist.append(macd2)
        if len(self._macd_hist) < self.smoother:
            return None
        d = sum(self._macd_hist) / len(self._macd_hist)
        prev = self._d_hist[-1] if self._d_hist else None
        self._d_hist.append(d)
        osc_min = len(self._d_hist) >= 3 and self._d_hist[-1] > self._d_hist[-2] and self._d_hist[-2] < self._d_hist[-3]
        osc_max = len(self._d_hist) >= 3 and self._d_hist[-1] < self._d_hist[-2] and self._d_hist[-2] > self._d_hist[-3]
        price_min = len(self._lows) >= 2 and l > self._lows[-1] and self._lows[-1] < self._lows[-2]
        price_max = len(self._highs) >= 2 and h < self._highs[-1] and self._highs[-1] > self._highs[-2]
        self._lows.append(l); self._highs.append(h)
        if osc_min:
            self._osc_mins.append((self._bar, d))
        if osc_max:
            self._osc_maxs.append((self._bar, d))
        bullish = bearish = False
        if osc_min and price_min and len(self._osc_mins) >= 2 and len(self._lows) >= 3:
            y7 = self._osc_mins[-1][1]; y8 = self._osc_mins[-2][1]
            y9 = self._lows[-2]; y6 = min(self._lows)
            bullish = y9 < y6 and y7 > y8
        if osc_max and price_max and len(self._osc_maxs) >= 2 and len(self._highs) >= 3:
            y3 = self._osc_maxs[-1][1]; y4 = self._osc_maxs[-2][1]
            y10 = self._highs[-2]; y2 = max(self._highs)
            bearish = y10 > y2 and y3 < y4
        if self.long_term and osc_min and self._lows:
            bullish = bullish or d > min(self._macd_hist)
        if self.long_term and osc_max and self._highs:
            bearish = bearish or d < max(self._macd_hist)
        exit_long = osc_max
        exit_short = osc_min
        if prev is None:
            return None
        return PpoSignals(bullish, bearish, exit_long, exit_short)
