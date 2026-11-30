"""Recover a residual using an exponentially weighted prior log-price fit."""
from math import isfinite, log, sqrt


def regime_fractions(history, buy_index, per_leg_fraction):
    rows = list(history)
    if (len(rows) < 2 or buy_index not in (0, 1)
            or not isfinite(per_leg_fraction) or not 0 < per_leg_fraction <= .5
            or any(len(row) != 2 or any(not isfinite(value) or value <= 0 for value in row) for row in rows)):
        raise ValueError('invalid paired regime sizing input')
    common = sum(log(rows[-1][i]) - log(rows[0][i]) for i in range(2)) / 2
    long_share = .25 if common > 0 else .75 if common < 0 else .5
    gross = 2 * per_leg_fraction
    allocations = [0., 0.]
    allocations[buy_index] = gross * long_share
    allocations[1-buy_index] = gross * (1-long_share)
    return tuple(allocations)


def direction(prices, history, score_threshold, decay):
    rows = list(history)
    if len(rows) < 13 or not 0 < decay <= 1:
        return None
    if any(not isfinite(v) or v <= 0 for row in rows + [prices] for v in row):
        return None
    fit = rows[:-1]
    weights = [decay ** age for age in reversed(range(len(fit)))]
    total = sum(weights)
    x = [log(row[1]) for row in fit]
    y = [log(row[0]) for row in fit]
    xm = sum(w*a for w, a in zip(weights, x))/total
    ym = sum(w*b for w, b in zip(weights, y))/total
    variance = sum(w*(a-xm)**2 for w, a in zip(weights, x))
    if not isfinite(variance) or variance <= 1e-12:
        return None
    beta = sum(w*(a-xm)*(b-ym) for w, a, b in zip(weights, x, y))/variance
    if not isfinite(beta) or not .1 <= beta <= 5:
        return None
    residuals = [b-ym-beta*(a-xm) for a, b in zip(x, y)]
    scale = sqrt(sum(w*r*r for w, r in zip(weights, residuals))/total)
    if not isfinite(scale) or scale <= 1e-12:
        return None
    def z(row):
        return (log(row[0])-ym-beta*(log(row[1])-xm))/scale
    previous, current = z(rows[-1]), z(prices)
    if previous <= -score_threshold < current:
        return 0, beta
    if previous >= score_threshold > current:
        return 1, beta
    return None
