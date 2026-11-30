from __future__ import annotations

from dataclasses import dataclass
from math import exp
from math import isfinite
from math import log
from math import sqrt

import numpy as np


def fit_ou_mle(values: np.ndarray, dt: float) -> tuple[float, float, float, float]:
    """用离散 OU 的闭式 MLE 返回 mean、drift、volatility 和平均对数似然。"""
    if len(values) < 3 or dt <= 0.0:
        raise ValueError("OU fit requires at least three values and positive dt")
    previous = np.asarray(values[:-1], dtype=float)
    current = np.asarray(values[1:], dtype=float)
    design = np.column_stack((np.ones_like(previous), previous))
    intercept, coefficient = np.linalg.lstsq(design, current, rcond=None)[0]

    # 源模型约束 drift 和 volatility 为正；离散 AR 系数因此必须位于 (0, 1)。
    coefficient = float(np.clip(coefficient, 1e-12, exp(-1e-5 * dt)))
    drift = -log(coefficient) / dt
    mean = float(intercept / (1.0 - coefficient))
    residuals = current - (mean * (1.0 - coefficient) + coefficient * previous)
    innovation_variance = max(float(np.dot(residuals, residuals) / len(values)), 1e-12)
    volatility = sqrt(innovation_variance * 2.0 * drift / (1.0 - coefficient * coefficient))
    average_log_likelihood = (
        -0.5 * log(2.0 * np.pi)
        - 0.5 * log(innovation_variance)
        - float(np.dot(residuals, residuals)) / (2.0 * len(values) * innovation_variance)
    )
    if not all(isfinite(item) for item in (mean, drift, volatility, average_log_likelihood)):
        raise ValueError("OU fit produced non-finite coefficients")
    return mean, drift, volatility, average_log_likelihood


def select_allocation(
    prices_a: np.ndarray,
    prices_b: np.ndarray,
    dt: float,
    allocation_steps: int = 100,
) -> tuple[float, float, float, float]:
    """在 0.01 到 1.00 的候选中选择 OU 平均对数似然最高的 B 配比。"""
    normalized_a = np.asarray(prices_a, dtype=float) / float(prices_a[0])
    normalized_b = np.asarray(prices_b, dtype=float) / float(prices_b[0])
    best: tuple[float, float, float, float, float] | None = None
    for allocation in np.linspace(0.01, 1.0, allocation_steps):
        mean, drift, volatility, likelihood = fit_ou_mle(
            normalized_a - float(allocation) * normalized_b,
            dt,
        )
        candidate = (likelihood, mean, drift, volatility, float(allocation))
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        raise ValueError("no allocation candidate was evaluated")
    _, mean, drift, volatility, allocation = best
    return mean, drift, volatility, allocation


def _bisect(function, lower: float, upper: float, iterations: int = 60) -> float:
    """在已验证异号的闭区间内执行确定性二分求根。"""
    lower_value = function(lower)
    upper_value = function(upper)
    if not isfinite(lower_value) or not isfinite(upper_value) or lower_value * upper_value > 0.0:
        raise ValueError("root is not bracketed")
    for _ in range(iterations):
        middle = (lower + upper) / 2.0
        middle_value = function(middle)
        if not isfinite(middle_value):
            raise ValueError("root function produced a non-finite value")
        if lower_value * middle_value <= 0.0:
            upper = middle
            upper_value = middle_value
        else:
            lower = middle
            lower_value = middle_value
    return (lower + upper) / 2.0


class OptimalStopping:
    """计算 OU 配对组合在 [0, 1] 内的最优入场与离场阈值。"""

    def __init__(self, mean: float, drift: float, volatility: float, rate: float, cost: float) -> None:
        if drift <= 0.0 or volatility <= 0.0 or rate <= 0.0:
            raise ValueError("OU and discount coefficients must be positive")
        self.mean = mean
        self.drift = drift
        self.volatility = volatility
        self.rate = rate
        self.cost = cost
        self.exit = _bisect(self._exit_equation, 0.0, 1.0)
        self._f_exit = self._f(self.exit)
        self.entry = _bisect(self._entry_equation, 0.0, 1.0)

    def _integral(self, x: float, *, reverse: bool) -> float:
        """在 z=u^(r/drift) 变量下用 Gauss-Legendre 计算源码的半无限积分。"""
        power = self.rate / self.drift
        coefficient = sqrt(2.0 * self.drift / self.volatility**2)
        signed = coefficient * ((self.mean - x) if reverse else (x - self.mean))
        upper_u = max(12.0, abs(signed) + 12.0)
        upper_z = upper_u**power
        nodes, weights = np.polynomial.legendre.leggauss(192)
        z = (nodes + 1.0) * upper_z / 2.0
        # 该换元消除了 u=0 处在 drift 较大时非常尖锐的可积奇点。
        u = np.exp(np.log(z) / power)
        exponent = np.clip(signed * u - 0.5 * u * u, -745.0, 700.0)
        return float(upper_z / (2.0 * power) * np.dot(weights, np.exp(exponent)))

    def _f(self, x: float) -> float:
        return self._integral(x, reverse=False)

    def _g(self, x: float) -> float:
        return self._integral(x, reverse=True)

    @staticmethod
    def _prime(function, x: float, step: float = 1e-4) -> float:
        return (function(x + step) - function(x)) / step

    def _exit_equation(self, value: float) -> float:
        return self._f(value) - (value - self.cost) * self._prime(self._f, value)

    def _position_value(self, value: float) -> float:
        if value < self.exit:
            return (self.exit - self.cost) * self._f(value) / self._f_exit
        return value - self.cost

    def _entry_equation(self, value: float) -> float:
        g_value = self._g(value)
        return (
            g_value * (self._prime(self._position_value, value) - 1.0)
            - self._prime(self._g, value) * (self._position_value(value) - value - self.cost)
        )


@dataclass(frozen=True)
class TrainedPairModel:
    """一次季度训练的信号阈值及归一化基准。"""

    allocation_b: float
    initial_price_a: float
    initial_price_b: float
    entry: float
    exit: float

    def value(self, price_a: float, price_b: float) -> float:
        return price_a / self.initial_price_a - self.allocation_b * price_b / self.initial_price_b


def train_pair_model(
    prices_a: np.ndarray,
    prices_b: np.ndarray,
    elapsed_days: int,
    allocation_steps: int = 100,
) -> TrainedPairModel:
    """从 252 根同步收盘价训练 OU 配比和最优停止阈值。"""
    if elapsed_days <= 0:
        raise ValueError("elapsed_days must be positive")
    mean, drift, volatility, allocation = select_allocation(
        prices_a,
        prices_b,
        1.0 / elapsed_days,
        allocation_steps,
    )
    stopping = OptimalStopping(mean, drift, volatility, rate=0.05, cost=0.05)
    return TrainedPairModel(
        allocation_b=allocation,
        initial_price_a=float(prices_a[-1]),
        initial_price_b=float(prices_b[-1]),
        entry=stopping.entry,
        exit=stopping.exit,
    )
