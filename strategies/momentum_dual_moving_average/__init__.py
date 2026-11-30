"""FMZ 433968 migration strategy package."""

from strategies.momentum_dual_moving_average.strategy import MomentumDualMovingAverageStrategy
from strategies.momentum_dual_moving_average.strategy import MomentumDualMovingAverageStrategyConfig


__all__ = [
    "MomentumDualMovingAverageStrategy",
    "MomentumDualMovingAverageStrategyConfig",
]
