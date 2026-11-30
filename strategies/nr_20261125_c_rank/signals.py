"""Ranked close displacement confirmed by high-low directional movement."""
from collections import deque


class SignalState:
    def __init__(self, lookback, atr_length, trend_length=48):
        self.lookback, self.atr_length = lookback, atr_length
        self.trend_length, self.trend = trend_length, None
        self.previous_close = self.previous_high = self.previous_low = None
        self.previous_deviation = self.atr = None
        self.count = 0
        self.samples = deque(maxlen=lookback)

    def advance(self, high, low, close):
        self.trend = close if self.trend is None else self.trend + 2 / (self.trend_length + 1) * (close - self.trend)
        tr = high - low if self.previous_close is None else max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        self.atr = tr if self.atr is None else self.atr + (tr - self.atr) / self.atr_length
        current = None
        if len(self.samples) == self.lookback and self.count >= self.atr_length and self.atr > 0:
            rank = sum(1 if close > x[0] else -1 if close < x[0] else 0 for x in self.samples) / self.lookback
            up, down = sum(x[1] for x in self.samples), sum(x[2] for x in self.samples)
            current = rank if (rank > 0 and up > down) or (rank < 0 and down > up) else 0.0
        if self.previous_close is not None:
            up, down = high - self.previous_high, self.previous_low - low
            self.samples.append((close, up if up > down and up > 0 else 0, down if down > up and down > 0 else 0))
        self.previous_high, self.previous_low, self.previous_close = high, low, close
        self.count += 1
        if current is None:
            return None
        previous, self.previous_deviation = self.previous_deviation, current
        return previous, current, self.atr
