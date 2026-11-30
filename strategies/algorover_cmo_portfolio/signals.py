"""Standalone completed-bar NEW10 signals; no execution or research imports.

compute(frame, cfg) returns ((long_entry, short_entry, long_exit, short_exit),
atr14). Input bars must already have the selected timeframe and chronological
order. No resampling, lookahead, or trading-window gate occurs in this module.
StreamingSignals starts at the SAME history inception as research. ATR is the
research first-TR-seeded Wilder recursion, not an arithmetic-mean-seeded ATR.
"""
from collections import deque
from copy import deepcopy

import numpy as np
import pandas as pd


def _cross(a, b):
    return (a > b) & (a.shift(1) <= (b.shift(1) if isinstance(b, pd.Series) else b))


def _raw(frame, cfg):
    p, family = cfg['params'], cfg['family']
    c, o, h, l = [frame[k] for k in ('close', 'open', 'high', 'low')]
    if family in ('dpo', 'cmo', 'kst', 'bop'):
        c = c.astype(float)
        values = {}
        if family == 'dpo':
            z = c.shift(p['n']//2+1) - c.rolling(p['n']).mean()
            warmup = p['n']
        elif family == 'cmo':
            d = c.diff()
            a = d.clip(lower=0).rolling(p['n']).sum()
            b = (-d.clip(upper=0)).rolling(p['n']).sum()
            z = 100*(a-b)/(a+b).replace(0, np.nan)
            values['signal'] = z.rolling(p['s']).mean()
            warmup = p['n']+p['s']
        elif family == 'kst':
            z = sum((j+1)*(100*(c/c.shift(r).replace(0, np.nan)-1)).rolling(s).mean()
                    for j, (r, s) in enumerate(zip(p['r'], p['s'])))
            values['signal'] = z.rolling(p['signal']).mean()
            warmup = max(r+s for r, s in zip(p['r'], p['s']))+p['signal']
        else:
            z = ((c-o)/(h-l).replace(0, np.nan)).rolling(p['n']).mean()
            warmup = p['n']
        values['z'] = z
        target = values.get('signal', 0)
        le = _cross(z, target)
        se = (z < target) & (z.shift(1) >= (target.shift(1) if isinstance(target, pd.Series) else target))
        valid = np.isfinite(frame[['open', 'high', 'low', 'close', 'volume']].to_numpy(dtype=float)).all(axis=1)
        for value in values.values():
            valid &= np.isfinite(value.to_numpy()) & np.isfinite(value.shift(1).to_numpy())
        valid[:warmup] = False
        return tuple(x.fillna(False).to_numpy(dtype=bool) & valid for x in (le, se, se, le))

    n, k = p['n'], p['k']
    body = (c-o).abs()
    up, down = c > o, c < o
    if family == 'dual_thrust':
        width = pd.concat([h.rolling(n).max()-c.rolling(n).min(),
                           c.rolling(n).max()-l.rolling(n).min()], axis=1).max(axis=1).shift()
        le, se = c > o+k*width, c < o-k*width
    elif family == 'engulfing':
        le = up & down.shift(fill_value=False) & (o <= c.shift()) & (c >= o.shift()) & (body >= k*body.shift())
        se = down & up.shift(fill_value=False) & (o >= c.shift()) & (c <= o.shift()) & (body >= k*body.shift())
    elif family == 'pin_bar':
        lower = pd.concat([o, c], axis=1).min(axis=1)-l
        upper = h-pd.concat([o, c], axis=1).max(axis=1)
        le = (lower >= k*body) & (upper <= body) & (body > 0) & (c > c.shift())
        se = (upper >= k*body) & (lower <= body) & (body > 0) & (c < c.shift())
    elif family == 'exhaustion':
        le = (down.rolling(n).sum().shift() == n) & up & (c > h.shift())
        se = (up.rolling(n).sum().shift() == n) & down & (c < l.shift())
    elif family == 'heikin_ashi':
        hc = frame[['open', 'high', 'low', 'close']].mean(axis=1)
        ho = np.zeros(len(frame))
        if len(frame):
            ho[0] = (o.iloc[0]+c.iloc[0])/2
        for i in range(1, len(frame)):
            ho[i] = (ho[i-1]+hc.iloc[i-1])/2
        up, down = hc > ho, hc < ho
        bu, be = up.rolling(n).sum() == n, down.rolling(n).sum() == n
        le, se = bu & ~bu.shift(fill_value=False), be & ~be.shift(fill_value=False)
        return tuple(x.fillna(False).to_numpy(bool) for x in (le, se, down, up))
    elif family == 'cci_breakout':
        tp = (h+l+c)/3
        mean = tp.rolling(n).mean()
        dev = tp.rolling(n).apply(lambda x: np.mean(np.abs(x-x.mean())), raw=True)
        z = (tp-mean)/(.015*dev.replace(0, np.nan))
        le, se = _cross(z, k), _cross(-z, k)
        return tuple(x.fillna(False).to_numpy(bool) for x in (le, se, _cross(-z, 0), _cross(z, 0)))
    else:
        raise ValueError(f'Unsupported NEW10 family: {family}')
    return tuple(x.fillna(False).to_numpy(bool) for x in (le, se, se, le))


def compute(frame, cfg):
    """Exact frozen-research batch output, including warmup NaNs and exits."""
    frame = frame.reset_index(drop=True)
    result = [x.copy() for x in _raw(frame, cfg)]
    result[2] |= result[1]
    result[3] |= result[0]
    c, h, l = [frame[k].astype(float) for k in ('close', 'high', 'low')]
    if cfg['trend_sma']:
        ma = c.rolling(cfg['trend_sma'], min_periods=cfg['trend_sma']).mean().to_numpy()
        result[0] &= c.to_numpy() > ma
        result[1] &= c.to_numpy() < ma
    tr = pd.concat([h-l, (h-c.shift(1)).abs(), (l-c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean().to_numpy()
    return tuple(result), atr


class StreamingSignals:
    """Bounded rolling windows with persistent inception-seeded ATR and HA.

    Supports the selected NEW10 parameters. Finite OHLCV bars are required.
    Rolling arithmetic can differ by roundoff from a full pandas history;
    batch ``compute`` is the exact reference API. No historical bars are
    dropped from recursive ATR/HA state. Each update costs at most 256 bars.
    """
    def __init__(self, cfg):
        self.cfg = deepcopy(cfg)
        self.history = deque(maxlen=256)
        self.count = 0
        self.atr = None
        self.prior_close = None
        self.ha_open = self.ha_close = None
        self.ha_up = deque(maxlen=int(cfg['params'].get('n', 2)))
        self.ha_down = deque(maxlen=int(cfg['params'].get('n', 2)))
        self.prior_bu = self.prior_be = False

    def update(self, row):
        """Consume one closed bar dict; return four bools and current ATR14."""
        bar = {k: float(row[k]) for k in ('open', 'high', 'low', 'close', 'volume')}
        if not all(np.isfinite(x) for x in bar.values()):
            raise ValueError('StreamingSignals requires finite OHLCV bars')
        self.history.append(bar)
        self.count += 1
        o, h, l, c = [bar[k] for k in ('open', 'high', 'low', 'close')]
        tr = h-l if self.prior_close is None else max(h-l, abs(h-self.prior_close), abs(l-self.prior_close))
        self.atr = tr if self.atr is None else (1-1/14)*self.atr+(1/14)*tr
        self.prior_close = c
        frame = pd.DataFrame(self.history)
        if self.cfg['family'] == 'heikin_ashi':
            self.ha_open = (o+c)/2 if self.ha_open is None else (self.ha_open+self.ha_close)/2
            self.ha_close = (o+h+l+c)/4
            up, down = self.ha_close > self.ha_open, self.ha_close < self.ha_open
            self.ha_up.append(up)
            self.ha_down.append(down)
            n = self.cfg['params']['n']
            bu = len(self.ha_up) == n and all(self.ha_up)
            be = len(self.ha_down) == n and all(self.ha_down)
            le, se = bu and not self.prior_bu, be and not self.prior_be
            flags = [le, se, down or se, up or le]
            self.prior_bu, self.prior_be = bu, be
        else:
            raw = _raw(frame, self.cfg)
            flags = [bool(x[-1]) for x in raw]
            flags[2] |= flags[1]
            flags[3] |= flags[0]
        trend = self.cfg['trend_sma']
        if trend:
            ma = frame.close.rolling(trend, min_periods=trend).mean().iloc[-1]
            flags[0] &= c > ma
            flags[1] &= c < ma
        return tuple(bool(x) for x in flags), self.atr if self.count >= 14 else float('nan')
