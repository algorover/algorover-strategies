"""Badger thesis math ported from Senpi — 24h breakout with volume conviction."""

from __future__ import annotations

from typing import Any


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH. Verbatim from Senpi badger scoring."""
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


def breakout_signal(closes: list[float], lookback: int) -> tuple[str | None, float]:
    """Return (direction, magnitude_pct) for a prior-range break on hourly closes."""
    if len(closes) < lookback + 1:
        return None, 0.0
    window = closes[-(lookback + 1) :]
    latest = window[-1]
    prior = window[:-1]
    if not prior or latest <= 0:
        return None, 0.0
    high = max(prior)
    low = min(prior)
    if high > 0 and latest > high:
        return "UP", ((latest - high) / high) * 100.0
    if low > 0 and latest < low:
        return "DOWN", ((low - latest) / low) * 100.0
    return None, 0.0


def volume_trend(volumes: list[float], lookback: int = 6) -> float:
    """Recent-half vs earlier-half average volume, percent change."""
    if len(volumes) < lookback:
        return 0.0
    vols = volumes[-lookback:]
    half = lookback // 2
    if half <= 0:
        return 0.0
    recent = sum(vols[-half:]) / half
    earlier = sum(vols[:half]) / half
    if earlier <= 0:
        return 0.0
    return ((recent - earlier) / earlier) * 100.0


def build_thesis(
    closes_1h: list[float],
    volumes_1h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Build OI-confirmed breakout thesis with Tier-B gates.

    Senpi open-interest and smart-money gates are replaced with:
      - volume rising (conviction proxy for OI build)
      - 4h + 1d trend alignment (replacing SM agreement)

    Score components (max ~10):
      +3/+2/+1 breakout magnitude
      +2 volume conviction confirmed
      +1 volume strongly rising
      +2 daily trend aligned
      +1 daily strong structure
      +1 4h structure confirms direction
      +1 1h volume rising bonus (>10%)
    """
    lookback = int(inputs.get("breakout_lookback_hours", inputs.get("breakoutLookbackHours", 24)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 5)))
    volume_rising_min_pct = float(inputs.get("volume_rising_min_pct", inputs.get("volumeRisingMinPct", 10.0)))
    volume_strong_pct = float(inputs.get("volume_strong_pct", inputs.get("volumeStrongPct", 20.0)))
    strong_structure = float(inputs.get("strong_structure", inputs.get("strongStructure", 0.8)))

    bo_dir, bo_mag = breakout_signal(closes_1h, lookback)
    if bo_dir is None:
        return None
    direction = "LONG" if bo_dir == "UP" else "SHORT"

    vol_pct = volume_trend(volumes_1h, trend_lookback)
    if vol_pct < volume_rising_min_pct:
        return None

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, _ = trend_structure(lows_4h, highs_4h, trend_lookback)
    if (direction == "LONG" and trend_4h != "BULLISH") or (direction == "SHORT" and trend_4h != "BEARISH"):
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if (direction == "LONG" and trend_1d != "BULLISH") or (direction == "SHORT" and trend_1d != "BEARISH"):
        return None

    score = 0.0
    reasons: list[str] = []

    if bo_mag >= 1.0:
        score += 3.0
    elif bo_mag >= 0.3:
        score += 2.0
    else:
        score += 1.0
    reasons.append(f"breakout_{bo_dir.lower()}_{bo_mag:+.2f}%")

    score += 2.0
    reasons.append(f"vol_conviction_{vol_pct:+.1f}%")
    if vol_pct >= volume_strong_pct:
        score += 1.0
        reasons.append("vol_strongly_rising")

    score += 2.0
    reasons.append(f"1d_aligned_{strength_1d:.0%}")
    if strength_1d >= strong_structure:
        score += 1.0
        reasons.append("1d_strong_structure")

    if (direction == "LONG" and trend_4h == "BULLISH") or (direction == "SHORT" and trend_4h == "BEARISH"):
        score += 1.0
        reasons.append(f"4h_confirms_{trend_4h.lower()}")

    if vol_pct > 10.0:
        score += 1.0
        reasons.append(f"vol_rising_{vol_pct:+.0f}%")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "breakout_dir": bo_dir,
        "breakout_mag_pct": round(bo_mag, 3),
        "volume_trend_pct": round(vol_pct, 2),
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
    }
