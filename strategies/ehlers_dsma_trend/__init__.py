"""Ehlers Deviation-Scaled Moving Average trend strategy."""

from strategies.ehlers_dsma_trend.strategy import (
    DeviationScaledMovingAverage,
    EhlersDsmaTrend,
    EhlersDsmaTrendConfig,
    dsma_cross_direction,
    position_actions,
    validate_parameters,
)

__all__ = [
    "DeviationScaledMovingAverage",
    "EhlersDsmaTrend",
    "EhlersDsmaTrendConfig",
    "dsma_cross_direction",
    "position_actions",
    "validate_parameters",
]
