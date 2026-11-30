"""Beaver thesis math ported from Senpi — 4h trend + 1h confirm, daily replaces SM gate."""

from __future__ import annotations

from typing import Any


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH. Verbatim from Senpi beaver scoring."""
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


def volume_trend(volumes: list[float], lookback: int = 6) -> float:
    """Percent change in avg(recent half) vs avg(prior half) volume. Ported verbatim."""
    if len(volumes) < lookback:
        return 0.0
    vols = volumes[-lookback:]
    half = lookback // 2
    recent = sum(vols[-half:]) / half if half > 0 else 1.0
    earlier = sum(vols[:half]) / half if half > 0 else 1.0
    if earlier <= 0:
        return 0.0
    return ((recent - earlier) / earlier) * 100.0


def build_thesis(
    lows_1h: list[float],
    highs_1h: list[float],
    volumes_1h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Build entry thesis from 4h trend structure with 1h confirm and daily alignment.

    Senpi Smart Money gates are replaced with daily trend alignment (Tier B).
    Score components (max ~9):
      +3 4h trend aligned
      +2 1h confirms 4h direction
      +2 daily trend aligned (replaces SM aligned)
      +1 daily strong structure (replaces SM strongly tilted >= 70%)
      +1 1h volume rising > 10%
    """
    lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 5)))
    strong_structure = float(inputs.get("strong_structure", inputs.get("strongStructure", 0.8)))
    volume_rising_pct = float(inputs.get("volume_rising_pct", inputs.get("volumeRisingPct", 10.0)))

    if len(lows_4h) < lookback or len(highs_4h) < lookback:
        return None
    if len(lows_1h) < lookback or len(highs_1h) < lookback:
        return None

    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, lookback)
    trend_1h, _ = trend_structure(lows_1h, highs_1h, lookback)
    if trend_4h == "NEUTRAL":
        return None

    direction = "LONG" if trend_4h == "BULLISH" else "SHORT"

    if len(lows_1d) < lookback or len(highs_1d) < lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, lookback)
    if trend_1d == "NEUTRAL":
        return None
    if (direction == "LONG" and trend_1d != "BULLISH") or (direction == "SHORT" and trend_1d != "BEARISH"):
        return None

    score = 3.0
    reasons = [f"4h_{trend_4h.lower()}_{strength_4h:.0%}"]

    if (direction == "LONG" and trend_1h == "BULLISH") or (direction == "SHORT" and trend_1h == "BEARISH"):
        score += 2.0
        reasons.append(f"1h_confirms_{trend_1h.lower()}")

    score += 2.0
    reasons.append(f"1d_aligned_{strength_1d:.0%}")
    if strength_1d >= strong_structure:
        score += 1.0
        reasons.append("1d_strong_structure")

    vol_pct = volume_trend(volumes_1h, lookback)
    if vol_pct > volume_rising_pct:
        score += 1.0
        reasons.append(f"vol_rising_{vol_pct:+.0f}%")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "trend_4h": trend_4h,
        "trend_4h_strength": round(strength_4h, 4),
        "trend_1h": trend_1h,
        "trend_1d": trend_1d,
        "volume_trend_pct": round(vol_pct, 3),
    }
