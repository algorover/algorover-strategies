"""Bald Eagle contrarian fade math ported from Senpi — overextended move proxy replaces SM."""

from __future__ import annotations

from typing import Any


DEFAULT_LEVERAGE_TIERS = [
    {"min_score": 10, "leverage": 7},
    {"min_score": 8, "leverage": 5},
]
DEFAULT_LEVERAGE = 5
MAX_LEVERAGE = 7


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def price_momentum(closes: list[float], n_bars: int = 1) -> float:
    """Percent change over the last n_bars closes."""
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old <= 0:
        return 0.0
    return ((new - old) / old) * 100.0


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH. Verbatim from Senpi bald-eagle."""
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
    """Recent-half vs earlier-half average volume, percent change."""
    if len(volumes) < lookback + 2:
        return 0.0
    vols = volumes[-(lookback + 2) :]
    half = lookback // 2
    if half <= 0:
        return 0.0
    recent = sum(vols[-half:]) / half
    earlier = sum(vols[:half]) / half
    if earlier <= 0:
        return 0.0
    return ((recent - earlier) / earlier) * 100.0


def fade_direction(crowd_direction: str) -> str:
    """Contrarian flip — fade crowd consensus."""
    return "SHORT" if crowd_direction == "LONG" else "LONG"


def get_leverage_for_score(
    score: float,
    tiers: list[dict[str, float | int]] | None = None,
    max_leverage: float = MAX_LEVERAGE,
) -> float:
    """Conviction-scaled leverage from Senpi bald-eagle."""
    if tiers is None:
        tiers = DEFAULT_LEVERAGE_TIERS
    for tier in tiers:
        if score >= float(tier["min_score"]):
            return min(float(tier["leverage"]), max_leverage)
    return DEFAULT_LEVERAGE


def score_overextended_move(
    crowd_direction: str,
    move_4h_pct: float,
    move_1h_pct: float,
    vol_trend_pct: float,
    mom_1h_pct: float,
    trend_4h: str,
    trend_strength: float,
    *,
    deep_exhaustion_pct: float = 3.0,
    exhaustion_pct: float = 1.5,
) -> tuple[float, list[str]]:
    """Score an overextended move in the crowd direction (SM scoring adapted for Tier B)."""
    score = 0.0
    reasons: list[str] = []
    abs_move = abs(move_4h_pct)

    if abs_move >= 5.0:
        score += 4.0
        reasons.append(f"dominant_move_{move_4h_pct:+.1f}%")
    elif abs_move >= 3.0:
        score += 3.0
        reasons.append(f"high_move_{move_4h_pct:+.1f}%")
    elif abs_move >= 2.0:
        score += 2.0
        reasons.append(f"solid_move_{move_4h_pct:+.1f}%")
    elif abs_move >= 1.0:
        score += 1.0
        reasons.append(f"base_move_{move_4h_pct:+.1f}%")

    if vol_trend_pct >= 30.0:
        score += 2.0
        reasons.append(f"deep_volume_{vol_trend_pct:+.0f}%")
    elif vol_trend_pct >= 15.0:
        score += 1.0
        reasons.append(f"active_volume_{vol_trend_pct:+.0f}%")

    if move_1h_pct > 1.0:
        score += 2.0
        reasons.append(f"momentum_surge_1h_{move_1h_pct:+.1f}%")
    elif move_1h_pct > 0.4:
        score += 1.0
        reasons.append(f"momentum_rising_1h_{move_1h_pct:+.1f}%")
    if abs(move_4h_pct) > 2.0 and move_1h_pct > 0:
        score += 1.0
        reasons.append(f"momentum_sustained_4h_{move_4h_pct:+.1f}%")

    if crowd_direction == "LONG" and move_4h_pct > 0.5:
        score += 2.0
        reasons.append(f"4h_aligned_{move_4h_pct:+.1f}%")
    elif crowd_direction == "SHORT" and move_4h_pct < -0.5:
        score += 2.0
        reasons.append(f"4h_aligned_{move_4h_pct:+.1f}%")
    elif crowd_direction == "LONG" and move_4h_pct > 0:
        score += 1.0
        reasons.append(f"4h_positive_{move_4h_pct:+.2f}%")
    elif crowd_direction == "SHORT" and move_4h_pct < 0:
        score += 1.0
        reasons.append(f"4h_positive_{move_4h_pct:+.2f}%")
    elif crowd_direction == "LONG" and move_4h_pct < -1.0:
        score -= 1.0
        reasons.append(f"4h_opposing_{move_4h_pct:+.1f}%")
    elif crowd_direction == "SHORT" and move_4h_pct > 1.0:
        score -= 1.0
        reasons.append(f"4h_opposing_{move_4h_pct:+.1f}%")

    if abs_move >= deep_exhaustion_pct:
        if (crowd_direction == "LONG" and move_4h_pct > 0) or (
            crowd_direction == "SHORT" and move_4h_pct < 0
        ):
            score += 2.0
            reasons.append(f"deep_exhaustion_{move_4h_pct:+.1f}%")
    elif abs_move >= exhaustion_pct:
        if (crowd_direction == "LONG" and move_4h_pct > 0) or (
            crowd_direction == "SHORT" and move_4h_pct < 0
        ):
            score += 1.0
            reasons.append(f"exhaustion_{move_4h_pct:+.1f}%")

    if trend_4h != "NEUTRAL":
        if (crowd_direction == "LONG" and trend_4h == "BULLISH") or (
            crowd_direction == "SHORT" and trend_4h == "BEARISH"
        ):
            score += 2.0
            reasons.append(f"4h_trend_{trend_4h.lower()}_{trend_strength:.0%}")
        elif (crowd_direction == "LONG" and trend_4h == "BEARISH") or (
            crowd_direction == "SHORT" and trend_4h == "BULLISH"
        ):
            score += 1.0
            reasons.append("4h_trend_fade_setup")

    if (crowd_direction == "LONG" and mom_1h_pct > 0.3) or (
        crowd_direction == "SHORT" and mom_1h_pct < -0.3
    ):
        score += 1.0
        reasons.append(f"1h_momentum_{mom_1h_pct:+.2f}%")

    if vol_trend_pct > 15.0:
        score += 1.0
        reasons.append(f"vol_rising_{vol_trend_pct:+.0f}%")

    return score, reasons


def build_thesis(
    closes_1h: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Detect overextended crowd move, score it, then emit the contrarian fade direction."""
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 8)))
    min_move_4h_pct = float(inputs.get("min_move_4h_pct", inputs.get("minMove4hPct", 1.0)))
    deep_exhaustion_pct = float(inputs.get("deep_exhaustion_pct", inputs.get("deepExhaustionPct", 3.0)))
    exhaustion_pct = float(inputs.get("exhaustion_pct", inputs.get("exhaustionPct", 1.5)))
    max_leverage = float(inputs.get("max_leverage", inputs.get("maxLeverage", MAX_LEVERAGE)))

    if len(closes_4h) < 2 or len(closes_1h) < 8:
        return None

    move_4h_pct = price_momentum(closes_4h, 1)
    if abs(move_4h_pct) < min_move_4h_pct:
        return None

    crowd_direction = "LONG" if move_4h_pct > 0 else "SHORT"
    move_1h_pct = price_momentum(closes_1h, 4)
    mom_1h_pct = price_momentum(closes_1h, 2)
    vol_trend_pct = volume_trend(volumes_1h, trend_lookback)

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, trend_strength = trend_structure(lows_4h, highs_4h, trend_lookback)

    score, reasons = score_overextended_move(
        crowd_direction,
        move_4h_pct,
        move_1h_pct,
        vol_trend_pct,
        mom_1h_pct,
        trend_4h,
        trend_strength,
        deep_exhaustion_pct=deep_exhaustion_pct,
        exhaustion_pct=exhaustion_pct,
    )
    if score < min_score:
        return None

    direction = fade_direction(crowd_direction)
    leverage = get_leverage_for_score(score, max_leverage=max_leverage)
    reasons.insert(0, f"contrarian_fade (crowd is {crowd_direction})")

    return {
        "direction": direction,
        "crowd_direction": crowd_direction,
        "score": score,
        "leverage": leverage,
        "reasons": reasons,
        "move_4h_pct": round(move_4h_pct, 3),
        "move_1h_pct": round(move_1h_pct, 3),
        "vol_trend_pct": round(vol_trend_pct, 2),
        "trend_4h": trend_4h,
    }
