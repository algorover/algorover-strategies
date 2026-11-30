"""Falcon momentum scorer ported from Senpi — 1h discovery momentum, 4h/1d replaces SM."""

from __future__ import annotations

from typing import Any


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def momentum_pct(closes: list[float], lookback: int) -> float | None:
    """Percent change of latest close vs close `lookback` bars ago."""
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def conversion_direction(momentum: float | None, min_momentum_pct: float) -> str | None:
    """Ride post-breakout momentum: LONG/SHORT or None if below magnitude floor."""
    if momentum is None or abs(momentum) < min_momentum_pct:
        return None
    return "LONG" if momentum > 0 else "SHORT"


def volume_trend(volumes: list[float], lookback: int = 6) -> float:
    """Recent-vs-earlier volume percent change over `lookback` bars."""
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
    higher_lows = sum(1 for i in range(1, len(recent_lows)) if recent_lows[i] > recent_lows[i - 1])
    lower_highs = sum(1 for i in range(1, len(recent_highs)) if recent_highs[i] < recent_highs[i - 1])
    total = lookback - 1
    if higher_lows >= total * 0.6:
        return "BULLISH", higher_lows / total
    if lower_highs >= total * 0.6:
        return "BEARISH", lower_highs / total
    return "NEUTRAL", 0.0


def build_thesis(
    closes_1h: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score 1h discovery momentum with 4h/1d trend alignment (Tier B, no SM/IPOP)."""
    lookback = int(inputs.get("momentum_lookback_bars", inputs.get("momentumLookbackBars", 6)))
    min_mom = float(inputs.get("min_momentum_pct", inputs.get("minMomentumPct", 3.0)))
    strong_mom = float(inputs.get("strong_momentum_pct", inputs.get("strongMomentumPct", 8.0)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 5)))
    trend_lookback = int(inputs.get("trend_lookback", 6))
    vol_trend_min = float(inputs.get("vol_trend_min_pct", 15.0))

    if len(closes_1h) < 8:
        return None

    mom = momentum_pct(closes_1h, lookback)
    direction = conversion_direction(mom, min_mom)
    if direction is None:
        return None

    if len(closes_4h) < lookback + 1:
        return None
    move_4h = momentum_pct(closes_4h, lookback)
    if move_4h is None:
        return None
    trend_4h_aligned = (direction == "LONG" and move_4h > 0) or (direction == "SHORT" and move_4h < 0)
    if not trend_4h_aligned:
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if trend_1d == "NEUTRAL":
        return None
    daily_aligned = (direction == "LONG" and trend_1d == "BULLISH") or (
        direction == "SHORT" and trend_1d == "BEARISH"
    )
    if not daily_aligned:
        return None

    vol_trend_pct = volume_trend(volumes_1h, lookback)

    score = 0
    reasons = [f"mom_{mom:+.1f}%"]
    score += 3
    if abs(mom) >= strong_mom:
        score += 2
        reasons.append(f"mom_strong_{mom:+.1f}%")
    if trend_4h_aligned:
        score += 1
        reasons.append(f"4h_aligned_{move_4h:+.1f}%")
    if daily_aligned:
        score += 1
        reasons.append(f"1d_aligned_{strength_1d:.0%}")
    if vol_trend_pct > vol_trend_min:
        score += 1
        reasons.append(f"vol_rising_{vol_trend_pct:+.0f}%")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "momentum_pct": round(mom, 2),
        "move_4h_pct": round(move_4h, 2),
        "trend_1d": trend_1d,
        "volume_trend_pct": round(vol_trend_pct, 2),
    }
