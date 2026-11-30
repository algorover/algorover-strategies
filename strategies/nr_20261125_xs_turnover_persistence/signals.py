"""Rank lag-one autocorrelation of each market's log-turnover changes."""
from collections import deque
from math import log, isfinite


class Feature:
    def __init__(self, lookback):
        self.changes = deque(maxlen=lookback+1)
        self.previous_turnover = None

    def advance(self, high, low, close, volume, turnover):
        if not all(isfinite(x) for x in (high, low, close, volume, turnover)) or close <= 0 or high < low or volume < 0 or turnover < 0:
            raise ValueError('invalid aggregate')
        result = None
        if turnover == 0:
            self.changes.clear()
            self.previous_turnover = None
            return None
        if self.previous_turnover is not None:
            self.changes.append(log(turnover)-log(self.previous_turnover))
        if len(self.changes) == self.changes.maxlen:
            xs, ys = list(self.changes)[:-1], list(self.changes)[1:]
            xm, ym = sum(xs)/len(xs), sum(ys)/len(ys)
            xx, yy = sum((x-xm)**2 for x in xs), sum((y-ym)**2 for y in ys)
            if xx > 0 and yy > 0:
                score = sum((x-xm)*(y-ym) for x,y in zip(xs,ys))/(xx*yy)**.5
                if isfinite(score):
                    result = (close, score)
        self.previous_turnover = turnover
        return result


class Aggregator:
    def __init__(self, minutes, lookback):
        self.interval = minutes*60_000_000_000
        self.minute = 60_000_000_000
        self.features = [Feature(lookback), Feature(lookback)]
        self.last = None
        self.aggregates = None
        self.gap = False

    def advance(self, now, bars):
        self.gap = False
        if self.last is not None and now != self.last+self.minute:
            raise ValueError('non-contiguous synchronized bars')
        self.last = now
        if self.aggregates is None:
            if now % self.interval != self.minute % self.interval:
                return None
            self.aggregates = [[float(b.high), float(b.low), float(b.close), float(b.volume), float(b.close)*float(b.volume)] for b in bars]
        else:
            for row,b in zip(self.aggregates,bars):
                row[0] = max(row[0], float(b.high))
                row[1] = min(row[1], float(b.low))
                row[2] = float(b.close)
                row[3] += float(b.volume)
                row[4] += float(b.close)*float(b.volume)
        if now % self.interval:
            return None
        values = tuple(f.advance(*row) for f,row in zip(self.features,self.aggregates))
        self.aggregates = None
        self.gap = any(value is None for value in values)
        return values if all(value is not None for value in values) else None


class Matcher:
    def __init__(self, threshold, lookback=12):
        self.threshold = threshold
        self.history = deque(maxlen=lookback)
        self.previous_gap = None

    def reset(self):
        self.history.clear()
        self.previous_gap = None

    def advance(self, values):
        current = log(values[0][0])-log(values[1][0])
        gap = values[0][1] - values[1][1]
        buy = None
        if len(self.history) == self.history.maxlen and self.previous_gap is not None:
            trend = self.history[-1] - self.history[0]
            if trend > 0 and self.previous_gap <= self.threshold < gap:
                buy = 0
            elif trend < 0 and self.previous_gap >= -self.threshold > gap:
                buy = 1
        self.history.append(current)
        self.previous_gap = gap
        return buy
