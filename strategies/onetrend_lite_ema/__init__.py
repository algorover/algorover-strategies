"""FMZ 489311 migration strategy package."""

from strategies.onetrend_lite_ema.strategy import OneTrendLiteEmaStrategy
from strategies.onetrend_lite_ema.strategy import OneTrendLiteEmaStrategyConfig


__all__ = [
    "OneTrendLiteEmaStrategy",
    "OneTrendLiteEmaStrategyConfig",
]
