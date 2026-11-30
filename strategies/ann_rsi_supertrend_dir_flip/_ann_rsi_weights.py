from __future__ import annotations

from math import sqrt, tanh as _stable_tanh


def tanh(v: float) -> float:
    """Numerically stable hyperbolic tangent for ANN activations."""
    return _stable_tanh(v)


def tangentdiff(current: float, previous: float | None) -> float:
    if previous is None or previous == 0.0:
        return 0.0
    return (current - previous) / previous


class _PineSma:
    def __init__(self, length: int) -> None:
        self.length = max(length, 1)
        self._cum = 0.0
        self._values: list[float] = []
        self.value = 0.0
        self.initialized = False

    def update(self, value: float) -> None:
        self._cum += value
        self._values.append(value)
        if len(self._values) > self.length:
            self._cum -= self._values.pop(0)
        if len(self._values) == self.length:
            self.value = self._cum / self.length
            self.initialized = True


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = max(length, 1)
        self.multiplier = 2.0 / (self.length + 1.0)
        self.value: float | None = None
        self.initialized = False

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
            self.initialized = True
            return value
        assert self.value is not None
        self.value = ((value - self.value) * self.multiplier) + self.value
        return self.value


class _PineRma:
    def __init__(self, length: int) -> None:
        self.length = max(length, 1)
        self.value = 0.0
        self.initialized = False

    def update(self, value: float) -> float:
        if not self.initialized:
            self.value = value
            self.initialized = True
            return value
        self.value = ((self.value * (self.length - 1)) + value) / self.length
        return self.value


class _PineRsi:
    def __init__(self, length: int) -> None:
        self.length = max(length, 1)
        self._rma_up = _PineRma(self.length)
        self._rma_down = _PineRma(self.length)
        self._prev: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, value: float) -> float:
        if self._prev is None:
            self._prev = value
            return self.value
        up = max(value - self._prev, 0.0)
        down = max(self._prev - value, 0.0)
        self._prev = value
        rs = self._rma_up.update(up) / max(self._rma_down.update(down), 1e-12)
        self.value = 100.0 - 100.0 / (1.0 + rs)
        self.initialized = True
        return self.value


class _AnnFeatureEngine:
    """Pine-compatible BB/MACD/RSI inputs for the fixed ANN weights."""

    def __init__(self) -> None:
        self._bb_sma = _PineSma(20)
        self._bb_ema = _PineEma(20)
        self._macd_fast = _PineEma(12)
        self._macd_slow = _PineEma(26)
        self._macd_signal = _PineEma(9)
        self._rsi = _PineRsi(14)
        self._sum_window: list[float] = []
        self._prev_close: float | None = None
        self._prev_volume: float | None = None
        self._prev_er: float | None = None
        self._prev_up: float | None = None
        self._prev_dn: float | None = None
        self._prev_rsi: float | None = None
        self._prev_macd_hist: float | None = None

    def update(self, close: float, volume: float) -> float | None:
        self._bb_sma.update(close)
        stdev_avg = self._bb_ema.update(close)
        if not self._bb_sma.initialized:
            return None

        e_r = self._bb_sma.value
        evar = (close - stdev_avg) * (close - stdev_avg)
        self._sum_window.append(evar)
        if len(self._sum_window) > 20:
            self._sum_window.pop(0)
        if len(self._sum_window) < 20:
            return None
        std_r = sqrt(sum(self._sum_window) / 20.0)
        upband = e_r + 2.0 * std_r
        dnband = e_r - 2.0 * std_r
        rsi = self._rsi.update(close)
        macd = self._macd_fast.update(close) - self._macd_slow.update(close)
        signal = self._macd_signal.update(macd)
        macd_hist = macd - signal

        inputs = [
            tangentdiff(volume, self._prev_volume),
            tangentdiff(dnband, self._prev_dn),
            tangentdiff(e_r, self._prev_er),
            tangentdiff(upband, self._prev_up),
            tangentdiff(rsi, self._prev_rsi),
            tangentdiff(macd_hist, self._prev_macd_hist),
        ]
        self._prev_volume = volume
        self._prev_dn = dnband
        self._prev_er = e_r
        self._prev_up = upband
        self._prev_rsi = rsi
        self._prev_macd_hist = macd_hist
        self._prev_close = close
        return ann_output(inputs)


def ann_output(inputs: list[float]) -> float:
    n = [tanh(v) for v in inputs]
    n6 = tanh(
        -2.580743 * n[0]
        + -1.883627 * n[1]
        + -3.512462 * n[2]
        + -0.891063 * n[3]
        + -0.767728 * n[4]
        + -0.542699 * n[5]
        + 0.221093
    )
    n7 = tanh(
        -0.131977 * n[0]
        + -1.543499 * n[1]
        + 0.019450 * n[2]
        + 0.041301 * n[3]
        + -0.926690 * n[4]
        + -0.797512 * n[5]
        + -1.804061
    )
    n8 = tanh(
        -0.587905 * n[0]
        + -7.528007 * n[1]
        + -5.273207 * n[2]
        + 1.633836 * n[3]
        + 6.099666 * n[4]
        + 3.509443 * n[5]
        + -4.384254
    )
    n9 = tanh(
        -1.026331 * n[0]
        + -1.289491 * n[1]
        + -1.702887 * n[2]
        + -1.052681 * n[3]
        + -1.031452 * n[4]
        + -0.597999 * n[5]
        + -1.178839
    )
    n10 = tanh(
        -5.393730 * n[0]
        + -2.486204 * n[1]
        + 3.655614 * n[2]
        + 1.051512 * n[3]
        + -2.763198 * n[4]
        + 6.062295 * n[5]
        + -6.367982
    )
    n11 = tanh(
        1.246882 * n[0]
        + -1.993206 * n[1]
        + 1.599518 * n[2]
        + 1.871801 * n[3]
        + 0.294797 * n[4]
        + -0.607512 * n[5]
        + -3.092821
    )
    n12 = tanh(
        -2.325161 * n[0]
        + -1.433500 * n[1]
        + -2.928094 * n[2]
        + -0.715416 * n[3]
        + -0.914663 * n[4]
        + -0.485397 * n[5]
        + -0.411227
    )
    n13 = tanh(
        -0.350585 * n[0]
        + -0.810108 * n[1]
        + -1.756149 * n[2]
        + -0.567176 * n[3]
        + -0.954021 * n[4]
        + -1.027830 * n[5]
        + -1.349766
    )
    hidden = [n6, n7, n8, n9, n10, n11, n12, n13]
    return tanh(
        2.588784 * hidden[0]
        + 0.100819 * hidden[1]
        + -5.305373 * hidden[2]
        + 1.167093 * hidden[3]
        + 3.770143 * hidden[4]
        + 1.269190 * hidden[5]
        + 2.090862 * hidden[6]
        + 0.839791 * hidden[7]
        + -0.196165
    )
