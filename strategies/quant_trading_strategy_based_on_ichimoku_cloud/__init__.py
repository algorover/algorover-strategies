"""Ichimoku price-cross strategy package."""

from .strategy import QuantTradingStrategyBasedOnIchimokuCloud
from .strategy import QuantTradingStrategyBasedOnIchimokuCloudConfig

__all__ = [
    "QuantTradingStrategyBasedOnIchimokuCloudConfig",
    "QuantTradingStrategyBasedOnIchimokuCloud",
]
