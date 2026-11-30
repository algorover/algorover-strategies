"""Lynx momentum scorer ported from Senpi — pct_move 4h/1h, daily replaces SM gate."""

from __future__ import annotations

from typing import Any


def pct_move(closes: list[float], lookback: int) -> float | None:
    """Percent change over `lookback` bars back. Verbatim from Senpi lynx scoring."""
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def trend_direction(strength_pct: float | None, threshold: float) -> str | None:
    """LONG/SHORT/None from a signed percent move vs an absolute threshold."""
    if strength_pct is None or abs(strength_pct) < threshold:
        return None
    return "LONG" if strength_pct > 0 else "SHORT"


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH."""
    if len(lows) < lookback or len(highs) < lookback:
        return "NEUTRAL", 0.0

    recent_lows = lows[-lookback:]
    recent_highs = highs[-lookback:]
    higher_lows = sum(1 for index in range(1, len(recent_lows)) if recent_lows[index] > recent_lows[index - 1])
    lower_highs = sum(1 for index in range(1, len(recent_highs)) if recent_highs[index] < recent_highs[index - 1])
    total = lookback - 1
    if higher_lows >= total * 0.6:
        return "BULLISH", higher_lows / total
    if lower_highs >= total * 0.6:
        return "BEARISH", lower_highs / total
    return "NEUTRAL", 0.0


def lynx_score(
    trend_strength_4h: float | None,
    trend_1h_aligned: bool,
    daily_aligned: bool,
    volume_rising: bool,
) -> int:
    """Compose Lynx score. Daily alignment replaces Senpi smart-money (+2). Max ~8."""
    score = 0
    if trend_strength_4h is None:
        return 0
    abs_t = abs(trend_strength_4h)
    if abs_t >= 4.0:
        score += 3
    elif abs_t >= 2.0:
        score += 2
    elif abs_t >= 1.0:
        score += 1
    if trend_1h_aligned:
        score += 2
    if daily_aligned:
        score += 2
    if volume_rising:
        score += 1
    return score


def build_thesis(
    closes_4h: list[float],
    volumes_4h: list[float],
    closes_1h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Build entry thesis from Lynx pct_move momentum with daily trend alignment (Tier B)."""
    move_4h_lookback = int(inputs.get("move_4h_lookback", 6))
    move_1h_lookback = int(inputs.get("move_1h_lookback", 4))
    move_4h_threshold = float(inputs.get("move_4h_threshold", 1.0))
    move_1h_min = float(inputs.get("move_1h_min", 0.5))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 4)))
    daily_lookback = int(inputs.get("daily_trend_lookback", inputs.get("trend_lookback", 6)))
    vol_ratio_threshold = float(inputs.get("vol_ratio_threshold", 1.3))

    if len(closes_4h) < 8 or len(closes_1h) < 8:
        return None

    move_4h = pct_move(closes_4h, move_4h_lookback)
    move_1h = pct_move(closes_1h, move_1h_lookback)
    direction = trend_direction(move_4h, move_4h_threshold)
    if direction is None:
        return None

    one_h_aligned = (
        move_1h is not None
        and ((move_1h > 0) == (move_4h > 0))
        and (abs(move_1h) >= move_1h_min)
    )

    if len(lows_1d) < daily_lookback or len(highs_1d) < daily_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, daily_lookback)
    if trend_1d == "NEUTRAL":
        return None
    daily_aligned = (direction == "LONG" and trend_1d == "BULLISH") or (
        direction == "SHORT" and trend_1d == "BEARISH"
    )
    if not daily_aligned:
        return None

    vol_rising = False
    if len(volumes_4h) >= 12:
        recent = sum(volumes_4h[-3:]) / 3
        baseline = sum(volumes_4h[-12:-3]) / 9
        vol_rising = baseline > 0 and (recent / baseline) >= vol_ratio_threshold

    score = lynx_score(move_4h, one_h_aligned, daily_aligned, vol_rising)
    if score < min_score:
        return None

    reasons = [f"trend4h_{move_4h:+.1f}%", f"score_{score}"]
    if one_h_aligned:
        reasons.append("1h_aligned")
    reasons.append(f"1d_aligned_{strength_1d:.0%}")
    if vol_rising:
        reasons.append("vol_rising")

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "trend_4h_pct": round(move_4h, 2),
        "trend_1h_pct": round(move_1h, 2) if move_1h is not None else 0.0,
        "trend_1d": trend_1d,
        "vol_rising": vol_rising,
    }
