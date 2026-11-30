"""Sheep thesis math ported from Senpi — triple EMA stack without Smart Money gates."""

from __future__ import annotations

from typing import Any


def ema(closes: list[float], period: int) -> float | None:
    """Exponential moving average. Verbatim from Senpi sheep scoring.py."""
    if not closes or len(closes) < period:
        return None
    k = 2.0 / (period + 1.0)
    seed = sum(closes[:period]) / period
    ema_val = seed
    for close in closes[period:]:
        ema_val = (close - ema_val) * k + ema_val
    return ema_val


def is_stacked_bullish(closes: list[float], fast_period: int, slow_period: int) -> bool:
    fast = ema(closes, fast_period)
    slow = ema(closes, slow_period)
    if fast is None or slow is None:
        return False
    return fast > slow


def stack_score(stacks: list[bool]) -> int:
    return sum(1 for stacked in stacks if stacked)


def fast_slow_spread(closes: list[float], fast_period: int, slow_period: int) -> float | None:
    fast = ema(closes, fast_period)
    slow = ema(closes, slow_period)
    if fast is None or slow is None or slow <= 0:
        return None
    return ((fast - slow) / slow) * 100.0


def build_thesis(
    closes_15m: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Build a long-only entry thesis from triple-timeframe EMA stacks.

    Smart Money bonuses from Senpi are omitted (Tier B). min_score is enforced here.
    """
    fast = int(inputs.get("ema_fast", inputs.get("emaFast", 9)))
    slow = int(inputs.get("ema_slow", inputs.get("emaSlow", 21)))
    min_stacked = int(inputs.get("min_stacked_frames", inputs.get("minStackedFrames", 3)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 4)))

    stacks = [
        is_stacked_bullish(closes_15m, fast, slow),
        is_stacked_bullish(closes_1h, fast, slow),
        is_stacked_bullish(closes_4h, fast, slow),
    ]
    score_stack = stack_score(stacks)
    if score_stack < min_stacked:
        return None

    spread_4h = fast_slow_spread(closes_4h, fast, slow) or 0.0
    spread_1h = fast_slow_spread(closes_1h, fast, slow) or 0.0

    score = 3.0
    reasons = ["stack_15m_1h_4h", f"spread_4h_{spread_4h:+.2f}%"]
    if spread_4h >= 1.0:
        score += 1.0
        reasons.append("trend_strong_4h")
    if spread_1h >= 0.5:
        score += 1.0
        reasons.append("trend_strong_1h")

    if score < min_score:
        return None

    return {
        "direction": "LONG",
        "score": score,
        "reasons": reasons,
        "spread_4h_pct": round(spread_4h, 2),
        "spread_1h_pct": round(spread_1h, 2),
        "stack_score": score_stack,
    }


def stack_intact(
    closes_15m: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
    inputs: dict[str, Any],
) -> bool:
    """True when all required EMA stacks remain bullish."""
    fast = int(inputs.get("ema_fast", inputs.get("emaFast", 9)))
    slow = int(inputs.get("ema_slow", inputs.get("emaSlow", 21)))
    min_stacked = int(inputs.get("min_stacked_frames", inputs.get("minStackedFrames", 3)))
    stacks = [
        is_stacked_bullish(closes_15m, fast, slow),
        is_stacked_bullish(closes_1h, fast, slow),
        is_stacked_bullish(closes_4h, fast, slow),
    ]
    return stack_score(stacks) >= min_stacked
