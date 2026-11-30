from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / len(window)


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._seed: list[float] = []

    def update(self, x: float) -> float | None:
        if self.v is None:
            self._seed.append(x)
            if len(self._seed) < self.n:
                return None
            self.v = sum(self._seed) / self.n
            return self.v
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


def dema_step(closes: deque[float], period: int) -> float | None:
    if len(closes) < period:
        return None
    ema1: float | None = None
    ema2: float | None = None
    for c in closes:
        ema1 = ema_step(ema1, c, period)
        ema2 = ema_step(ema2, ema1, period)
    if ema1 is None or ema2 is None:
        return None
    return 2 * ema1 - ema2

from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._seed: list[float] = []

    def update(self, x: float) -> float | None:
        if self.v is None:
            self._seed.append(x)
            if len(self._seed) < self.n:
                return None
            self.v = sum(self._seed) / self.n
            return self.v
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


class _Atr:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


class _Rsi:
    def __init__(self, n: int) -> None:
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.value: float | None = None
        self.prev: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        self.prev = self.value
        if lo == 0:
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


import math


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def linreg_slope(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    y = values[-length:]
    n = len(y)
    x_mean = (n - 1) / 2.0
    y_mean = sum(y) / n
    num = sum((i - x_mean) * (yi - y_mean) for i, yi in enumerate(y))
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return num / den


class _Adx:
    def __init__(self, di_len: int, adx_len: int) -> None:
        self._tr = _Rma(di_len)
        self._pdm = _Rma(di_len)
        self._mdm = _Rma(di_len)
        self._adx = _Rma(adx_len)
        self._pc: tuple[float, float, float] | None = None
        self.adx: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = (h, l, c)
            return None
        ph, pl, pc = self._pc
        self._pc = (h, l, c)
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        tr_v, pdm_v, mdm_v = self._tr.update(tr), self._pdm.update(pdm), self._mdm.update(mdm)
        if None in (tr_v, pdm_v, mdm_v) or tr_v == 0:
            return self.adx
        dx = (
            abs(100 * pdm_v / tr_v - 100 * mdm_v / tr_v)
            / max(100 * pdm_v / tr_v + 100 * mdm_v / tr_v, 1e-12)
            * 100
        )
        self.adx = self._adx.update(dx)
        return self.adx

from math import isfinite


def _sma(values: list[float | None], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    for index in range(length - 1, len(values)):
        window = values[index - length + 1 : index + 1]
        if all(value is not None for value in window):
            result[index] = sum(float(value) for value in window) / length
    return result


def _ema(values: list[float], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) < length:
        return result
    value = sum(values[:length]) / length
    result[length - 1] = value
    alpha = 2.0 / (length + 1.0)
    for index in range(length, len(values)):
        value = alpha * values[index] + (1.0 - alpha) * value
        result[index] = value
    return result


def _rma(values: list[float], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) < length:
        return result
    value = sum(values[:length]) / length
    result[length - 1] = value
    for index in range(length, len(values)):
        value = (value * (length - 1) + values[index]) / length
        result[index] = value
    return result


def _last_pair(values: list[float | None]) -> tuple[float | None, float | None]:
    if len(values) < 2:
        return None, None
    return values[-1], values[-2]


def _rating_direction(rating: float) -> int:
    if rating > 0:
        return 1
    if rating < 0:
        return -1
    return 0


class RatingSnapshot:
    def __init__(self, moving_average_rating: float, oscillator_rating: float, rating: float) -> None:
        self.moving_average_rating = moving_average_rating
        self.oscillator_rating = oscillator_rating
        self.rating = rating


class RatingSignalModel:

    def __init__(
        self,
        *,
        rsi_length: int,
        stoch_k: int,
        stoch_d: int,
        stoch_smooth: int,
        cci_length: int,
        momentum_length: int,
        macd_fast: int,
        macd_slow: int,
        adx_smoothing: int,
        di_length: int,
        bbp_ema_length: int,
        wpr_length: int,
        uo_length_1: int,
        uo_length_2: int,
        uo_length_3: int,
    ) -> None:
        self.rsi_length = rsi_length
        self.stoch_k = stoch_k
        self.stoch_d = stoch_d
        self.stoch_smooth = stoch_smooth
        self.cci_length = cci_length
        self.momentum_length = momentum_length
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.adx_smoothing = adx_smoothing
        self.di_length = di_length
        self.bbp_ema_length = bbp_ema_length
        self.wpr_length = wpr_length
        self.uo_lengths = (uo_length_1, uo_length_2, uo_length_3)
        self.opens: list[float] = []
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.closes: list[float] = []
        self.volumes: list[float] = []

    def update(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> RatingSnapshot | None:
        self.opens.append(open_)
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        self.volumes.append(volume)
        if len(self.closes) < 200:
            return None
        return self._snapshot()

    def _snapshot(self) -> RatingSnapshot:
        close = self.closes[-1]
        average_lengths = (10, 20, 30, 50, 100, 200) * 2 + (9, 20)
        average_scores = [
            -1 if _sma([*self.closes], length)[-1] > close else 1
            for length in average_lengths
        ]
        moving_average_rating = sum(average_scores) / 15.0

        oscillator_scores = [
            self._rsi_score(),
            self._stoch_score(self.closes, self.stoch_k),
            self._adx_score(),
            self._cci_score(),
            self._stoch_rsi_score(),
            self._awesome_score(),
            self._momentum_score(),
            self._macd_score(),
            self._wpr_score(),
            self._uo_score(),
            self._bbp_score(),
        ]
        oscillator_rating = sum(oscillator_scores) / 11.0
        rating = (moving_average_rating + oscillator_rating) / 2.0
        return RatingSnapshot(moving_average_rating, oscillator_rating, rating)

    def _rsi_series(self) -> list[float | None]:
        changes = [0.0] + [
            self.closes[index] - self.closes[index - 1]
            for index in range(1, len(self.closes))
        ]
        gains = _rma([max(change, 0.0) for change in changes], self.rsi_length)
        losses = _rma([max(-change, 0.0) for change in changes], self.rsi_length)
        result: list[float | None] = []
        for gain, loss in zip(gains, losses):
            if gain is None or loss is None:
                result.append(None)
            elif loss == 0:
                result.append(100.0)
            elif gain == 0:
                result.append(0.0)
            else:
                result.append(100.0 - 100.0 / (1.0 + gain / loss))
        return result

    def _rsi_score(self) -> int:
        current, previous = _last_pair(self._rsi_series())
        if current is None or previous is None:
            return 0
        if current > 70 and current < previous:
            return -1
        if current < 30 and current > previous:
            return 1
        return 0

    def _stoch_series(
        self,
        source: list[float],
        length: int,
        smooth_length: int,
        signal_length: int,
        highs: list[float] | None = None,
        lows: list[float] | None = None,
    ) -> tuple[list[float | None], list[float | None]]:
        high_values = self.highs if highs is None else highs
        low_values = self.lows if lows is None else lows
        raw: list[float | None] = [None] * len(source)
        for index in range(length - 1, len(source)):
            highest = max(high_values[index - length + 1 : index + 1])
            lowest = min(low_values[index - length + 1 : index + 1])
            spread = highest - lowest
            raw[index] = 0.0 if spread == 0 else 100.0 * (source[index] - lowest) / spread
        smooth = _sma(raw, smooth_length)
        return smooth, _sma(smooth, signal_length)

    def _stoch_score(self, source: list[float], length: int) -> int:
        k_values, d_values = self._stoch_series(
            source,
            length,
            self.stoch_smooth,
            self.stoch_d,
        )
        k_value, d_value = k_values[-1], d_values[-1]
        if k_value is None or d_value in (None, 0.0):
            return 0
        spread = (k_value / d_value - 1.0) * 100.0
        if k_value > 80 and spread < 0:
            return -1
        if k_value < 20 and spread > 0:
            return 1
        return 0

    def _cci_score(self) -> int:
        values: list[float | None] = [None] * len(self.closes)
        length = self.cci_length
        for index in range(length - 1, len(self.closes)):
            window = self.closes[index - length + 1 : index + 1]
            mean = sum(window) / length
            deviation = sum(abs(value - mean) for value in window) / length
            values[index] = 0.0 if deviation == 0 else (self.closes[index] - mean) / (0.015 * deviation)
        current, previous = _last_pair(values)
        if current is None or previous is None:
            return 0
        if current > 100 and current > previous:
            return -1
        if current < -100 and current < previous:
            return 1
        return 0

    def _awesome_score(self) -> int:
        midpoint = [(high + low) / 2.0 for high, low in zip(self.highs, self.lows)]
        fast = _sma([*midpoint], 5)
        slow = _sma([*midpoint], 34)
        values = [
            None if left is None or right is None else left - right
            for left, right in zip(fast, slow)
        ]
        current, previous = _last_pair(values)
        if current is None or previous is None:
            return 0
        if current > 0 and current > previous:
            return 1
        if current < 0 and current < previous:
            return -1
        return 0

    def _momentum_score(self) -> int:
        value = self.closes[-1] - self.closes[-1 - self.momentum_length]
        return 1 if value > 0 else -1

    def _macd_score(self) -> int:
        fast = _ema(self.closes, self.macd_fast)[-1]
        slow = _ema(self.closes, self.macd_slow)[-1]
        if fast is None or slow is None:
            return 0
        return 1 if fast - slow > 0 else -1

    def _stoch_rsi_score(self) -> int:
        rsi_values = self._rsi_series()
        finite_rsi = [0.0 if value is None else value for value in rsi_values]
        k_values, d_values = self._stoch_series(
            finite_rsi,
            self.stoch_k,
            self.stoch_d,
            self.stoch_smooth,
            finite_rsi,
            finite_rsi,
        )
        k_value, d_value = k_values[-1], d_values[-1]
        if k_value is None or d_value in (None, 0.0):
            return 0
        spread = (k_value / d_value - 1.0) * 100.0
        if k_value > 80 and spread < 0:
            return -1
        if k_value < 20 and spread > 0:
            return 1
        return 0

    def _wpr_score(self) -> int:
        values: list[float | None] = [None] * len(self.closes)
        length = self.wpr_length
        for index in range(length - 1, len(self.closes)):
            highest = max(self.highs[index - length + 1 : index + 1])
            lowest = min(self.lows[index - length + 1 : index + 1])
            spread = highest - lowest
            values[index] = 0.0 if spread == 0 else 100.0 * (self.closes[index] - highest) / spread
        current, previous = _last_pair(values)
        if current is None or previous is None:
            return 0
        if current < -80 and current > previous:
            return 1
        if current > -20 and current < previous:
            return -1
        return 0

    def _uo_score(self) -> int:
        bp: list[float] = []
        true_range: list[float] = []
        for index, close in enumerate(self.closes):
            previous_close = self.closes[index - 1] if index else close
            high = max(self.highs[index], previous_close)
            low = min(self.lows[index], previous_close)
            bp.append(close - low)
            true_range.append(high - low)
        averages: list[float] = []
        for length in self.uo_lengths:
            denominator = sum(true_range[-length:])
            averages.append(0.0 if denominator == 0 else sum(bp[-length:]) / denominator)
        value = 100.0 * (4.0 * averages[0] + 2.0 * averages[1] + averages[2]) / 7.0
        if value >= 70:
            return 1
        if value <= 30:
            return -1
        return 0

    def _adx_score(self) -> int:
        plus_dm = [0.0]
        minus_dm = [0.0]
        true_ranges = [self.highs[0] - self.lows[0]]
        for index in range(1, len(self.closes)):
            up = self.highs[index] - self.highs[index - 1]
            down = self.lows[index - 1] - self.lows[index]
            plus_dm.append(up if up > down and up > 0 else 0.0)
            minus_dm.append(down if down > up and down > 0 else 0.0)
            true_ranges.append(
                max(
                    self.highs[index] - self.lows[index],
                    abs(self.highs[index] - self.closes[index - 1]),
                    abs(self.lows[index] - self.closes[index - 1]),
                ),
            )
        tr_rma = _rma(true_ranges, self.di_length)
        plus_rma = _rma(plus_dm, self.di_length)
        minus_rma = _rma(minus_dm, self.di_length)
        plus: list[float | None] = []
        minus: list[float | None] = []
        for tr_value, plus_value, minus_value in zip(tr_rma, plus_rma, minus_rma):
            if tr_value in (None, 0.0) or plus_value is None or minus_value is None:
                plus.append(None)
                minus.append(None)
            else:
                plus.append(100.0 * plus_value / tr_value)
                minus.append(100.0 * minus_value / tr_value)
        dx = [
            0.0 if left is None or right is None or left + right == 0 else 100.0 * abs(left - right) / (left + right)
            for left, right in zip(plus, minus)
        ]
        adx_value = _rma(dx, self.adx_smoothing)[-1]
        plus_value, minus_value = plus[-1], minus[-1]
        if adx_value is None or plus_value is None or minus_value in (None, 0.0):
            return 0
        spread = (plus_value / minus_value - 1.0) * 100.0
        if adx_value >= 20 and spread > 0:
            return 1
        if adx_value >= 20 and spread < 0:
            return -1
        return 0

    def _bbp_score(self) -> int:
        ema_values = _ema(self.closes, self.bbp_ema_length)
        if len(ema_values) < 2 or ema_values[-1] is None or ema_values[-2] is None:
            return 0
        bulls = [
            None if ema is None else high - ema
            for high, ema in zip(self.highs, ema_values)
        ]
        bears = [
            None if ema is None else low - ema
            for low, ema in zip(self.lows, ema_values)
        ]
        current_bull, previous_bull = _last_pair(bulls)
        current_bear, previous_bear = _last_pair(bears)
        score = 0
        if current_bear is not None and previous_bear is not None and current_bear < 0 and current_bear > previous_bear:
            score = 1
        if current_bull is not None and previous_bull is not None and current_bull > 0 and current_bull < previous_bull:
            score = -1
        return score




class _SupertrendTv:
    def __init__(self, mult: float, period: int) -> None:
        self.mult = mult
        self._atr = _Atr(period)
        self.trend = 1
        self._up1 = self._dn1 = 0.0
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[int, float]:
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None or self._pc is None:
            self._pc = c
            return self.trend, hl2
        up = hl2 - self.mult * atr
        up = max(up, self._up1) if c > self._up1 else up
        self._up1 = up
        dn = hl2 + self.mult * atr
        dn = min(dn, self._dn1) if c < self._dn1 else dn
        self._dn1 = dn
        if self.trend == -1 and c > self._dn1:
            self.trend = 1
        elif self.trend == 1 and c < self._up1:
            self.trend = -1
        st = dn if self.trend == 1 else up
        self._pc = c
        return self.trend, st


class _Adx:
    def __init__(self, di_len: int, adx_len: int) -> None:
        self._tr = _Rma(di_len)
        self._pdm = _Rma(di_len)
        self._mdm = _Rma(di_len)
        self._adx = _Rma(adx_len)
        self._pc: tuple[float, float, float] | None = None
        self.adx: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = (h, l, c)
            return None
        ph, pl, pc = self._pc
        self._pc = (h, l, c)
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        tr_v, pdm_v, mdm_v = self._tr.update(tr), self._pdm.update(pdm), self._mdm.update(mdm)
        if None in (tr_v, pdm_v, mdm_v) or tr_v == 0:
            return self.adx
        dx = abs(100 * pdm_v / tr_v - 100 * mdm_v / tr_v) / max(100 * pdm_v / tr_v + 100 * mdm_v / tr_v, 1e-12) * 100
        self.adx = self._adx.update(dx)
        return self.adx
STRATEGY_SLUG = "tv-vwap-mr-169e6"


class VwapMr169e6Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 20
    atr_len: PositiveInt = 10
    atr_mult: PositiveFloat = 1.5
    stop_atr: PositiveFloat = 0.2
    tp_risk_mult: PositiveFloat = 2.0
    risk_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.15
    max_equivalent_leverage: PositiveFloat = 10.0


class _VwapSession:
    def __init__(self) -> None:
        self._day: int | None = None
        self._pv = self._vol = self._pv2 = 0.0

    def update(self, day: int, typical: float, vol: float) -> tuple[float, float, float] | None:
        if self._day != day:
            self._day = day
            self._pv = self._vol = self._pv2 = 0.0
        self._pv += typical * vol
        self._vol += vol
        self._pv2 += typical * typical * vol
        if self._vol <= 0:
            return None
        vwap = self._pv / self._vol
        var = max(self._pv2 / self._vol - vwap * vwap, 0.0)
        sd = var ** 0.5
        return vwap, vwap + sd, vwap - sd


class VwapMr169e6(Strategy):
    def __init__(self, config: VwapMr169e6Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._vwap = _VwapSession()
        self._atr = _Atr(int(config.atr_len))
        self._highs: deque[float] = deque(maxlen=int(config.lookback) + 3)
        self._lows: deque[float] = deque(maxlen=int(config.lookback) + 3)
        self._prev_c: float | None = None
        self._prev_o: float | None = None
        self._prev_out_upper = False
        self._prev_out_lower = False
        self._bull_prev = False
        self._bear_prev = False
        self._long_stop: float | None = None
        self._long_tp: float | None = None
        self._short_stop: float | None = None
        self._short_tp: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = bar.volume.as_double()
        dt = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc)
        bands = self._vwap.update(dt.date().toordinal(), (h + l + c) / 3.0, vol)
        atr_v = self._atr.update(h, l, c)
        if bands is None or atr_v is None or self._prev_c is None or self._prev_o is None:
            self._prev_c, self._prev_o = c, o
            return
        vwap, upper, lower = bands
        out_up = self._prev_c > upper
        out_lo = self._prev_c < lower
        body = abs(c - o)
        rng = h - l
        valid = rng > 0 and rng <= atr_v * float(self.config.atr_mult)
        hi20 = max(list(self._highs)) if self._highs else h
        lo20 = min(list(self._lows)) if self._lows else l
        close_pos = (c - l) / rng if rng else 0.0
        hammer = body <= rng * 0.3 and (min(o, c) - l) >= body * 2 and (h - max(o, c)) <= body
        star = body <= rng * 0.3 and (h - max(o, c)) >= body * 2 and (min(o, c) - l) <= body
        bull_setup = (hammer or (body <= rng * 0.2)) and l <= lo20
        bear_setup = (star or (body <= rng * 0.2)) and h >= hi20
        bull_conf = bull_setup and close_pos >= 0.7 and valid and out_lo
        bear_conf = bear_setup and close_pos <= 0.3 and valid and out_up
        long_once = bull_conf and not self._bull_prev
        short_once = bear_conf and not self._bear_prev
        if long_once:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            stop = l - atr_v * 0.01
            entry = c
            risk = max(entry - stop, atr_v * float(self.config.stop_atr))
            self._long_stop, self._long_tp = stop, entry + risk * float(self.config.tp_risk_mult)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.BUY)
        if short_once:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            stop = h + atr_v * 0.01
            entry = c
            risk = max(stop - entry, atr_v * float(self.config.stop_atr))
            self._short_stop, self._short_tp = stop, entry - risk * float(self.config.tp_risk_mult)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and self._long_stop and self._long_tp:
            if l <= self._long_stop or h >= self._long_tp:
                self.close_all_positions(iid, reduce_only=True)
                self._long_stop = self._long_tp = None
        if self.portfolio.is_net_short(iid) and self._short_stop and self._short_tp:
            if h >= self._short_stop or l <= self._short_tp:
                self.close_all_positions(iid, reduce_only=True)
                self._short_stop = self._short_tp = None
        self._highs.append(h)
        self._lows.append(l)
        self._bull_prev, self._bear_prev = bull_conf, bear_conf
        self._prev_c, self._prev_o = c, o

    def _open(self, price: float, side: OrderSide) -> None:
        if self.instrument is None:
            return
        try:
            snap = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price
            )
            c = self.config
            d = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snap.current_equity,
                current_gross_exposure=snap.current_gross_exposure,
                reserved_open_order_exposure=snap.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            qty = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=float(qty),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
            emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": d.target_notional,
                "current_equity": snap.current_equity,
                "current_gross_exposure": snap.current_gross_exposure,
                "reserved_open_order_exposure": snap.reserved_open_order_exposure,
                "maximum_notional": d.maximum_notional,
                "quantity": float(qty),
                "actual_notional": minimums.actual_notional,
            },
        )
            self.submit_order(self.order_factory.market(self.config.instrument_id, side, qty))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(self, reason=str(exc))
