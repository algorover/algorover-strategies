"""Relative-price trend and RSI recovery, confirmed by normalized quote turnover."""
from math import log


class VolumeBars:
    def __init__(self, interval_ns):
        self.interval_ns = interval_ns
        self.start = self.last = None
        self.turnover = [0., 0.]

    def advance(self, now, prices, volumes):
        if min(prices) <= 0 or min(volumes) < 0:
            raise ValueError('invalid minute prices or volumes')
        if self.last is not None and now - self.last != 60_000_000_000:
            raise ValueError('stale or unordered observations')
        self.last = now
        if self.start is None:
            self.start = now
        for i in range(2):
            self.turnover[i] += prices[i] * volumes[i]
        if now % self.interval_ns:
            return None
        complete = now - self.start >= self.interval_ns
        result = (*prices, *self.turnover) if complete else None
        self.start = now
        self.turnover = [0., 0.]
        return result


def _rsi(values):
    changes = [b - a for a, b in zip(values, values[1:])]
    gains = sum(max(change, 0) for change in changes)
    losses = sum(max(-change, 0) for change in changes)
    return 100 * gains / (gains + losses) if gains + losses else 50


def direction(current, history, score_threshold, volume_ratio_threshold):
    rows = list(history)
    if len(rows) < 12 or min(current[:2]) <= 0 or min(rows[-1][:2]) <= 0:
        return None
    means = [sum(row[i + 2] for row in rows) / len(rows) for i in range(2)]
    if min(means) <= 0:
        return None
    ratios = [current[i + 2] / means[i] for i in range(2)]
    values = [log(row[0] / row[1]) for row in rows]
    width = max(3, len(values) // 4)
    trend = sum(values[-width:]) / width - sum(values) / len(values)
    previous = _rsi(values[-7:])
    latest = _rsi(values[-6:] + [log(current[0] / current[1])])
    if trend > 0 and previous <= score_threshold < latest and ratios[0] >= volume_ratio_threshold * ratios[1]:
        return 0
    if trend < 0 and previous >= 100 - score_threshold > latest and ratios[1] >= volume_ratio_threshold * ratios[0]:
        return 1
    return None
