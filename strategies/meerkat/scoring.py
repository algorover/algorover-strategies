"""Meerkat thesis math ported from Senpi — momentum-event sniper without SM feed."""

from __future__ import annotations

from typing import Any


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return default


def momentum_tier(magnitude_pct: float, tier2_min: float, tier3_min: float) -> int:
    magnitude = abs(safe_float(magnitude_pct))
    if magnitude >= tier3_min:
        return 3
    if magnitude >= tier2_min:
        return 2
    return 1


def event_score(tier: int, fresh: bool, trend_aligned: bool, vol_rising: bool) -> int:
    score = {1: 1, 2: 2, 3: 3}.get(tier, 0)
    if fresh:
        score += 2
    if trend_aligned:
        score += 1
    if vol_rising:
        score += 1
    return score


def volume_rising(volumes_1h: list[float], threshold: float = 0.15) -> bool:
    if len(volumes_1h) < 6:
        return False
    vols = volumes_1h[-6:]
    recent = sum(vols[-3:]) / 3.0
    earlier = sum(vols[:3]) / 3.0
    return earlier > 0 and (recent - earlier) / earlier > threshold


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    if len(lows) < lookback or len(highs) < lookback:
        return "NEUTRAL", 0.0

    recent_lows = lows[-lookback:]
    recent_highs = highs[-lookback:]
    higher_lows = sum(
        1 for index in range(1, len(recent_lows)) if recent_lows[index] > recent_lows[index - 1]
    )
    lower_highs = sum(
        1 for index in range(1, len(recent_highs)) if recent_highs[index] < recent_highs[index - 1]
    )
    total = lookback - 1
    if higher_lows >= total * 0.6:
        return "BULLISH", higher_lows / total
    if lower_highs >= total * 0.6:
        return "BEARISH", lower_highs / total
    return "NEUTRAL", 0.0


def pct_move(closes: list[float], lookback: int = 1) -> float | None:
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def build_thesis(
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    volumes_1h: list[float],
    event_age_minutes: float | None,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Build momentum-event thesis for a single ETH instrument (Tier B).

    Senpi's leaderboard momentum-event feed and smart-money lean are replaced with:
      - 4-hour bar momentum magnitude as the event
      - freshness measured from the 4-hour bar close
      - 4-hour plus daily trend alignment as conviction bonuses
    """
    min_tier = int(inputs.get("min_tier", inputs.get("minTier", 2)))
    tier2_min = float(inputs.get("tier2_min_pct", inputs.get("tier2MinPct", 5.0)))
    tier3_min = float(inputs.get("tier3_min_pct", inputs.get("tier3MinPct", 10.0)))
    max_age = float(inputs.get("max_event_age_minutes", inputs.get("maxEventAgeMinutes", 30.0)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 4)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    strong_structure = float(inputs.get("strong_structure", inputs.get("strongStructure", 0.8)))

    momentum = pct_move(closes_4h, 1)
    if momentum is None:
        return None

    direction = "LONG" if momentum > 0 else "SHORT" if momentum < 0 else None
    if direction is None:
        return None

    tier = momentum_tier(momentum, tier2_min, tier3_min)
    if tier < min_tier:
        return None

    fresh = event_age_minutes is None or event_age_minutes <= max_age
    if not fresh:
        return None

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, trend_lookback)

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)

    trend_aligned = (direction == "LONG" and trend_4h == "BULLISH") or (
        direction == "SHORT" and trend_4h == "BEARISH"
    )
    vol_rising = volume_rising(volumes_1h)

    score = event_score(tier, fresh, trend_aligned, vol_rising)
    reasons = [f"momentum_event_{direction}", f"tier_{tier}", f"mag_{momentum:+.1f}%"]
    if fresh:
        reasons.append(
            "fresh" if event_age_minutes is None else f"fresh_{event_age_minutes:.0f}min"
        )
    if trend_aligned:
        reasons.append(f"trend_confirms_{strength_4h:.0%}")
    if strength_1d >= strong_structure:
        score += 1
        reasons.append(f"1d_strong_{strength_1d:.0%}")
    if vol_rising:
        reasons.append("vol_rising")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": float(score),
        "reasons": reasons,
        "tier": tier,
        "magnitude_pct": round(momentum, 2),
        "age_min": round(event_age_minutes, 1) if event_age_minutes is not None else None,
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
        "vol_rising": vol_rising,
    }
