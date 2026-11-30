from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ma-rating-trend-flip"

_MA_PERIODS = (10, 20, 30, 50, 100, 200)


def _rating_ma(ma: float | None, src: float) -> int | None:
    if ma is None:
        return None
    if ma == src:
        return 0
    return 1 if ma < src else -1


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period


class _EmaState:
    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._count = 0
        self._seed_sum = 0.0
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._count += 1
            self._seed_sum += value
            if self._count < self.period:
                return None
            self.value = self._seed_sum / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _RmaState:
    def __init__(self, period: int) -> None:
        self.period = period
        self._count = 0
        self._seed_sum = 0.0
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._count += 1
            self._seed_sum += value
            if self._count < self.period:
                return None
            self.value = self._seed_sum / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class _WmaState:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._den = period * (period + 1) / 2.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(v * w for v, w in zip(self._values, range(1, self.period + 1))) / self._den


class _LinregState:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        window = list(self._values)
        n = len(window)
        x_mean = (n - 1) / 2.0
        y_mean = sum(window) / n
        num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window))
        den = sum((i - x_mean) ** 2 for i in range(n))
        if den == 0.0:
            return window[-1]
        slope = num / den
        intercept = y_mean - slope * x_mean
        return intercept + slope * (n - 1)


class _AlmaState:
    def __init__(self, period: int, offset: float = 0.85, sigma: float = 6.0) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        m = offset * (period - 1)
        s = period / sigma
        self._weights = [math.exp(-((i - m) ** 2) / (2 * s * s)) for i in range(period)]
        self._w_sum = sum(self._weights)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(w * v for w, v in zip(self._weights, self._values)) / self._w_sum


class _DemaState:
    def __init__(self, period: int) -> None:
        self._ema1 = _EmaState(period)
        self._ema2 = _EmaState(period)

    def update(self, value: float) -> float | None:
        ema1 = self._ema1.update(value)
        if ema1 is None:
            return None
        ema2 = self._ema2.update(ema1)
        if ema2 is None:
            return None
        return 2 * ema1 - ema2


class _HmaState:
    def __init__(self, period: int) -> None:
        half = max(period // 2, 1)
        sqrt_len = max(int(round(math.sqrt(period))), 1)
        self._wma_half = _WmaState(half)
        self._wma_full = _WmaState(period)
        self._wma_out = _WmaState(sqrt_len)

    def update(self, value: float) -> float | None:
        wma_half = self._wma_half.update(value)
        wma_full = self._wma_full.update(value)
        if wma_half is None or wma_full is None:
            return None
        return self._wma_out.update(2 * wma_half - wma_full)


class _TemaState:
    def __init__(self, period: int) -> None:
        self._ema1 = _EmaState(period)
        self._ema2 = _EmaState(period)
        self._ema3 = _EmaState(period)

    def update(self, value: float) -> float | None:
        e1 = self._ema1.update(value)
        if e1 is None:
            return None
        e2 = self._ema2.update(e1)
        if e2 is None:
            return None
        e3 = self._ema3.update(e2)
        if e3 is None:
            return None
        return 3 * (e1 - e2) + e3


class _ZlemaState:
    def __init__(self, period: int) -> None:
        self.lag = (period - 1) // 2
        self._history: deque[float] = deque(maxlen=self.lag + 1)
        self._ema = _EmaState(period)

    def update(self, value: float) -> float | None:
        self._history.append(value)
        src_lag = value if len(self._history) <= self.lag else self._history[0]
        return self._ema.update(value + value - src_lag)


class _TrimaState:
    def __init__(self, period: int) -> None:
        nm = int(round((period + 1) / 2))
        self._inner = _RollingSma(nm)
        self._outer = _RollingSma(nm)

    def update(self, value: float) -> float | None:
        inner = self._inner.update(value)
        if inner is None:
            return None
        return self._outer.update(inner)


class _VwmaState:
    def __init__(self, period: int) -> None:
        self.period = period
        self._pv: deque[float] = deque(maxlen=period)
        self._volumes: deque[float] = deque(maxlen=period)

    def update(self, close: float, volume: float) -> float | None:
        self._pv.append(close * volume)
        self._volumes.append(volume)
        if len(self._pv) < self.period:
            return None
        vol_sum = sum(self._volumes)
        if vol_sum == 0.0:
            return None
        return sum(self._pv) / vol_sum


class _T3State:
    def __init__(self, period: int, v_factor: float = 0.7) -> None:
        self._ema1 = _EmaState(period)
        self._ema2 = _EmaState(period)
        self._ema3 = _EmaState(period)
        self._ema4 = _EmaState(period)
        self._ema5 = _EmaState(period)
        self._ema6 = _EmaState(period)
        vf = v_factor
        self._c1 = -(vf**3)
        self._c2 = 3 * vf**2 + 3 * vf**3
        self._c3 = -6 * vf**2 - 3 * vf - 3 * vf**3
        self._c4 = 1 + 3 * vf + vf**3 + 3 * vf**2

    def update(self, value: float) -> float | None:
        e1 = self._ema1.update(value)
        if e1 is None:
            return None
        e2 = self._ema2.update(e1)
        if e2 is None:
            return None
        e3 = self._ema3.update(e2)
        if e3 is None:
            return None
        e4 = self._ema4.update(e3)
        if e4 is None:
            return None
        e5 = self._ema5.update(e4)
        if e5 is None:
            return None
        e6 = self._ema6.update(e5)
        if e6 is None:
            return None
        return self._c1 * e6 + self._c2 * e5 + self._c3 * e4 + self._c4 * e3


class _FramaState:
    def __init__(self, period: int) -> None:
        self.period = period
        self.n = period if period % 2 == 0 else period + 1
        self._bar_index = 0
        self._highs: deque[float] = deque(maxlen=self.n)
        self._lows: deque[float] = deque(maxlen=self.n)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        self._bar_index += 1
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self.n:
            return None
        n = self.n
        half = n // 2
        highs = list(self._highs)
        lows = list(self._lows)
        n3 = (max(highs) - min(lows)) / n
        hl_len = max(half - 1, 1)
        n1 = (max(highs[-hl_len:]) - min(lows[-hl_len:])) / half
        hh = highs[-1 - half]
        ll = lows[-1 - half]
        for offset in range(half, n):
            h_i = highs[-1 - offset]
            l_i = lows[-1 - offset]
            if h_i > hh:
                hh = h_i
            if l_i < ll:
                ll = l_i
        n2 = (hh - ll) / half
        dimen = 0.0
        if n1 > 0 and n2 > 0 and n3 > 0:
            dimen = (math.log(n1 + n2) - math.log(n3)) / math.log(2)
        alpha = math.exp(-4.6 * (dimen - 1))
        alpha = max(0.01, min(1.0, alpha))
        prev = self.value if self.value is not None else 1.0
        filt = alpha * close + (1.0 - alpha) * prev
        if self._bar_index < n + 1:
            filt = close
        self.value = filt
        return self.value


class _VidyaState:
    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._prev_close: float | None = None
        self._mom_up: deque[float] = deque(maxlen=period)
        self._mom_down: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        mom = close - self._prev_close
        self._prev_close = close
        self._mom_up.append(max(mom, 0.0))
        self._mom_down.append(-min(mom, 0.0))
        if len(self._mom_up) < self.period:
            return None
        up_sum = sum(self._mom_up)
        down_sum = sum(self._mom_down)
        denom = up_sum + down_sum
        out = (up_sum - down_sum) / denom if denom else 0.0
        cmo = abs(out)
        prev = self.value if self.value is not None else 0.0
        self.value = close * self.alpha * cmo + prev * (1.0 - self.alpha * cmo)
        return self.value


class _JmaState:
    def __init__(self, period: int, power: int = 2, phase: int = 50) -> None:
        if phase < -100:
            phase_ratio = 0.5
        elif phase > 100:
            phase_ratio = 2.5
        else:
            phase_ratio = phase / 100.0 + 1.5
        self.phase_ratio = phase_ratio
        beta = 0.45 * (period - 1) / (0.45 * (period - 1) + 2)
        self.alpha = beta**power
        self.beta = beta
        self._ma1 = 0.0
        self._det0 = 0.0
        self._jma = 0.0
        self._det1 = 0.0
        self._count = 0

    def update(self, close: float) -> float | None:
        self._count += 1
        self._ma1 = (1.0 - self.alpha) * close + self.alpha * self._ma1
        self._det0 = (close - self._ma1) * (1.0 - self.beta) + self.beta * self._det0
        ma2 = self._ma1 + self.phase_ratio * self._det0
        self._det1 = (ma2 - self._jma) * (1.0 - self.alpha) ** 2 + self.alpha**2 * self._det1
        self._jma = self._jma + self._det1
        return self._jma


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self.period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self.period:
            return None
        return (min(self._lows) + max(self._highs)) / 2.0


class _DonchianMid:
    """Ichimoku donchian: avg(lowest(len), highest(len)) on high/low."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self.period:
            return None
        return (min(self._lows) + max(self._highs)) / 2.0


class _FramaState:
    def __init__(self, period: int) -> None:
        self._n = period + 1 if period % 2 else period
        self._half = self._n // 2
        self._bar_index = 0
        self._highs: deque[float] = deque(maxlen=self._n)
        self._lows: deque[float] = deque(maxlen=self._n)
        self.value: float | None = None

    def update(self, close: float, high: float, low: float) -> float | None:
        self._bar_index += 1
        self._highs.append(high)
        self._lows.append(low)
        if self._bar_index < self._n + 1:
            self.value = close
            return self.value
        if len(self._highs) < self._n:
            return self.value
        highs = list(self._highs)
        lows = list(self._lows)
        n = self._n
        half = self._half
        n3 = (max(highs) - min(lows)) / n
        first_len = half - 1
        if first_len > 0:
            n1 = (max(highs[-first_len:]) - min(lows[-first_len:])) / half
        else:
            n1 = 0.0
        hh = highs[-(1 + half)]
        ll = lows[-(1 + half)]
        for i in range(half, n):
            h = highs[-(1 + i)]
            l = lows[-(1 + i)]
            if h > hh:
                hh = h
            if l < ll:
                ll = l
        n2 = (hh - ll) / half
        dimen = 0.0
        if n1 > 0.0 and n2 > 0.0 and n3 > 0.0:
            dimen = (math.log(n1 + n2) - math.log(n3)) / math.log(2.0)
        alpha = math.exp(-4.6 * (dimen - 1.0))
        alpha = max(0.01, min(1.0, alpha))
        prev = self.value if self.value is not None else 1.0
        self.value = alpha * close + (1.0 - alpha) * prev
        return self.value


class _VidyaState:
    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._prev_close: float | None = None
        self._ups: deque[float] = deque(maxlen=period)
        self._downs: deque[float] = deque(maxlen=period)
        self.value = 0.0

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        mom = close - self._prev_close
        self._prev_close = close
        self._ups.append(max(mom, 0.0))
        self._downs.append(-min(mom, 0.0))
        if len(self._ups) < self.period:
            return None
        up_sum = sum(self._ups)
        down_sum = sum(self._downs)
        denom = up_sum + down_sum
        cmo = abs((up_sum - down_sum) / denom) if denom else 0.0
        self.value = close * self.alpha * cmo + self.value * (1.0 - self.alpha * cmo)
        return self.value


class _JmaState:
    def __init__(self, period: int, power: int = 2, phase: int = 50) -> None:
        beta = 0.45 * (period - 1) / (0.45 * (period - 1) + 2.0)
        self.alpha = beta**power
        self.beta = beta
        if phase < -100:
            self.phase_ratio = 0.5
        elif phase > 100:
            self.phase_ratio = 2.5
        else:
            self.phase_ratio = phase / 100.0 + 1.5
        self.ma1 = 0.0
        self.det0 = 0.0
        self.ma2 = 0.0
        self.det1 = 0.0
        self.jma = 0.0

    def update(self, close: float) -> float:
        self.ma1 = (1.0 - self.alpha) * close + self.alpha * self.ma1
        self.det0 = (close - self.ma1) * (1.0 - self.beta) + self.beta * self.det0
        self.ma2 = self.ma1 + self.phase_ratio * self.det0
        self.det1 = (self.ma2 - self.jma) * (1.0 - self.alpha) ** 2 + (self.alpha**2) * self.det1
        self.jma = self.jma + self.det1
        return self.jma


class _T3State:
    def __init__(self, period: int, v_factor: float = 0.7) -> None:
        self._ema1 = _EmaState(period)
        self._ema2 = _EmaState(period)
        self._ema3 = _EmaState(period)
        self._ema4 = _EmaState(period)
        self._ema5 = _EmaState(period)
        self._ema6 = _EmaState(period)
        vf = v_factor
        self._c1 = -(vf**3)
        self._c2 = 3.0 * vf**2 + 3.0 * vf**3
        self._c3 = -6.0 * vf**2 - 3.0 * vf - 3.0 * vf**3
        self._c4 = 1.0 + 3.0 * vf + vf**3 + 3.0 * vf**2

    def update(self, close: float) -> float | None:
        e1 = self._ema1.update(close)
        if e1 is None:
            return None
        e2 = self._ema2.update(e1)
        if e2 is None:
            return None
        e3 = self._ema3.update(e2)
        if e3 is None:
            return None
        e4 = self._ema4.update(e3)
        if e4 is None:
            return None
        e5 = self._ema5.update(e4)
        if e5 is None:
            return None
        e6 = self._ema6.update(e5)
        if e6 is None:
            return None
        return self._c1 * e6 + self._c2 * e5 + self._c3 * e4 + self._c4 * e3


class _PeriodMaSet:
    def __init__(self, period: int) -> None:
        self.period = period
        self.sma = _RollingSma(period)
        self.ema = _EmaState(period)
        self.alma = _AlmaState(period) if period != 30 else None
        self.rma = _RmaState(period)
        self.linreg = _LinregState(period)
        self.vwma = _VwmaState(period)
        self.dema = _DemaState(period)
        self.hma = _HmaState(period)
        self.tema = _TemaState(period)
        self.zlema = _ZlemaState(period)
        self.trima = _TrimaState(period)
        self.frama = _FramaState(period)
        self.vidya = _VidyaState(period)
        self.jma = _JmaState(period)
        self.t3 = _T3State(period)


class _KamaState:
    def __init__(self, period: int, fast: int = 2, slow: int = 30) -> None:
        self.period = period
        self.fast = fast
        self.slow = slow
        self.value: float | None = None
        self._closes: deque[float] = deque(maxlen=period + 2)

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) <= self.period:
            return None
        closes = list(self._closes)
        change = abs(closes[-1] - closes[-1 - self.period])
        volatility = sum(abs(closes[i] - closes[i - 1]) for i in range(-self.period, 0))
        er = change / volatility if volatility else 0.0
        fast_sc = 2.0 / (self.fast + 1)
        slow_sc = 2.0 / (self.slow + 1)
        smooth = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        if self.value is None:
            self.value = close
        else:
            self.value = self.value + smooth * (close - self.value)
        return self.value


class _MaRatingEngine:
    def __init__(self) -> None:
        self._bar_count = 0
        self._period_sets = {p: _PeriodMaSet(p) for p in _MA_PERIODS}
        self._kama: dict[int, _KamaState] = {p: _KamaState(p) for p in _MA_PERIODS}
        self._donchian9 = _DonchianMid(9)
        self._donchian26 = _DonchianMid(26)
        self._donchian52 = _DonchianMid(52)
        self._prev_close: float | None = None
        self._prev_conv: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> float | None:
        self._bar_count += 1
        if self._bar_count < 30:
            return None
        rating_sum = 0.0
        rating_count = 0

        def add_rating(ma: float | None) -> None:
            nonlocal rating_sum, rating_count
            score = _rating_ma(ma, close)
            if score is not None:
                rating_sum += score
                rating_count += 1

        for period, ma_set in self._period_sets.items():
            add_rating(ma_set.sma.update(close))
            add_rating(ma_set.ema.update(close))
            if ma_set.alma is not None:
                add_rating(ma_set.alma.update(close))
            add_rating(ma_set.rma.update(close))
            add_rating(ma_set.linreg.update(close))
            add_rating(ma_set.vwma.update(close, volume))
            add_rating(ma_set.dema.update(close))
            add_rating(ma_set.hma.update(close))
            add_rating(self._kama[period].update(close))
            add_rating(ma_set.frama.update(close, high, low))
            add_rating(ma_set.vidya.update(close))
            add_rating(ma_set.jma.update(close))
            add_rating(ma_set.tema.update(close))
            add_rating(ma_set.zlema.update(close))
            add_rating(ma_set.trima.update(close))
            add_rating(ma_set.t3.update(close))

        conv = self._donchian9.update(high, low)
        base = self._donchian26.update(high, low)
        lead2 = self._donchian52.update(high, low)
        lead1 = (conv + base) / 2 if conv is not None and base is not None else None
        prev_close = self._prev_close
        prev_conv = self._prev_conv
        if (
            lead1 is not None
            and lead2 is not None
            and prev_close is not None
            and prev_conv is not None
            and base is not None
            and conv is not None
        ):
            bull = (
                lead1 > lead2
                and close > lead1
                and close < base
                and prev_close < prev_conv
                and close > conv
            )
            bear = (
                lead2 > lead1
                and close < lead2
                and close > base
                and prev_close > prev_conv
                and close < conv
            )
            ic = 1 if bull else (-1 if bear else 0)
            rating_sum += ic
            rating_count += 1
        self._prev_close = close
        self._prev_conv = conv
        return rating_sum / rating_count if rating_count else None


class MultiMaRatingTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_rating_threshold: PositiveFloat = 0.95
    short_rating_threshold: float = -0.75
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MultiMaRatingTrendFlip(Strategy):
    """Ultra moving-average consensus rating sticky long/short flips.

    FMZ index 4324 (Multi-Moving-Average-Rating-Trend-Strategy.md). Averages
    bullish/bearish scores across 17 MA families (SMA, EMA, ALMA, RMA, LSMA,
    VWMA, DEMA, HMA, KAMA, FRAMA, VIDYA, JMA, TEMA, ZLEMA, TRIMA, T3) plus
    Ichimoku donchian gate; long at ``ratingMA >= 0.95``, short at ``<= -0.75``.
    Pine ``getSignal2`` uses ``ratingMA`` only. Source ``period: 1m``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MultiMaRatingTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._engine = _MaRatingEngine()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        rating = self._engine.update(high, low, close, volume)
        if rating is None:
            return None
        long_sig = rating >= float(self.config.long_rating_threshold)
        short_sig = rating <= float(self.config.short_rating_threshold)
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._engine = _MaRatingEngine()
        self._exit_pending = False
        self._deferred_entry = None
