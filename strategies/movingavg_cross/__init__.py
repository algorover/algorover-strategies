"""公开策略和配置供 Runtime 发现。"""

from .strategy import MovingAverageConfirmation, MovingAverageConfirmationConfig

__all__ = ["MovingAverageConfirmation", "MovingAverageConfirmationConfig"]
