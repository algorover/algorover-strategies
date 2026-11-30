"""Fade range-scaled close-location pressure on unusually light volume."""
from collections import deque


class SignalState:
    def __init__(self, lookback, atr_length, trend_length=48):
        self.lookback, self.atr_length = lookback, atr_length
        self.trend_length, self.trend = trend_length, None
        self.previous_close = self.previous_deviation = self.atr = None
        self.count = 0
        self.volumes = deque(maxlen=lookback)

    def advance(self, high, low, close, volume):
        self.trend = close if self.trend is None else self.trend+2/(self.trend_length+1)*(close-self.trend)
        tr = high-low if self.previous_close is None else max(high-low, abs(high-self.previous_close), abs(low-self.previous_close))
        current = None
        if len(self.volumes) == self.lookback and self.count >= self.atr_length and self.atr > 0:
            average = sum(self.volumes)/self.lookback
            width = high-low
            location = (2*close-high-low)/width if width > 0 else 0.0
            current = -location*tr/self.atr if average > 0 and volume < 0.8*average else 0.0
        self.atr = tr if self.atr is None else self.atr+(tr-self.atr)/self.atr_length
        self.volumes.append(volume)
        self.previous_close = close
        self.count += 1
        if current is None:
            return None
        previous = self.previous_deviation
        self.previous_deviation = current
        return previous, current, self.atr
