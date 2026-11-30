"""Otter thesis math ported from Senpi — OI velocity with volume conviction proxy."""

from __future__ import annotations

from typing import Any


SAMPLES_FOR_1H = 12
SAMPLES_FOR_4H = 48
MIN_SAMPLES_TO_FIRE = SAMPLES_FOR_1H

LEVERAGE_TIERS = [
    {"min_score": 13, "leverage": 10},
    {"min_score": 11, "leverage": 7},
    {"min_score": 9, "leverage": 5},
]
DEFAULT_LEVERAGE = 5


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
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


def time_of_day_modifier(hour: int) -> tuple[int, str | None]:
    if 4 <= hour < 14:
        return 1, "tod_active_window"
    if hour >= 18 or hour < 2:
        return -2, "tod_chop_zone"
    return 0, None


def compute_deltas(closes: list[float], volumes: list[float]) -> dict[str, float | int | None] | None:
    """Compute 1h/4h volume (OI proxy) and price deltas from 5m bar history."""
    n = len(closes)
    if n < MIN_SAMPLES_TO_FIRE + 1 or len(volumes) < n:
        return None

    current_px = closes[-1]
    vol_1h = sum(volumes[-SAMPLES_FOR_1H:])
    vol_prev_1h = sum(volumes[-(SAMPLES_FOR_1H * 2) : -SAMPLES_FOR_1H])
    px_1h_ago = closes[-(SAMPLES_FOR_1H + 1)]

    out: dict[str, float | int | None] = {
        "samples": n,
        "current_px": current_px,
        "vol_delta_1h_pct": None,
        "price_delta_1h_pct": None,
        "vol_delta_4h_pct": None,
        "price_delta_4h_pct": None,
    }

    if vol_prev_1h > 0:
        out["vol_delta_1h_pct"] = (vol_1h - vol_prev_1h) / vol_prev_1h * 100.0
    if px_1h_ago > 0:
        out["price_delta_1h_pct"] = (current_px - px_1h_ago) / px_1h_ago * 100.0

    if n >= SAMPLES_FOR_4H + 1:
        vol_4h = sum(volumes[-SAMPLES_FOR_4H:])
        vol_prev_4h = sum(volumes[-(SAMPLES_FOR_4H * 2) : -SAMPLES_FOR_4H])
        px_4h_ago = closes[-(SAMPLES_FOR_4H + 1)]
        if vol_prev_4h > 0:
            out["vol_delta_4h_pct"] = (vol_4h - vol_prev_4h) / vol_prev_4h * 100.0
        if px_4h_ago > 0:
            out["price_delta_4h_pct"] = (current_px - px_4h_ago) / px_4h_ago * 100.0

    return out


def get_leverage_for_score(score: float, tiers: list[dict[str, float | int]] | None = None) -> float:
    for tier in tiers or LEVERAGE_TIERS:
        if score >= float(tier["min_score"]):
            return float(tier["leverage"])
    return float(DEFAULT_LEVERAGE)


def build_thesis(
    closes_5m: list[float],
    volumes_5m: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    hour_utc: int,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Build OI-velocity thesis with Tier-B gates.

    Senpi open-interest and smart-money gates are replaced with:
      - volume delta over 1h/4h (conviction proxy for OI velocity)
      - 4h + 1d trend alignment (replacing SM agreement)
    """
    min_vol_delta = float(inputs.get("min_vol_delta_1h_pct", inputs.get("minOiDelta1hPct", 5.0)))
    min_price_align = float(inputs.get("min_price_align_pct", inputs.get("minPriceAlignPct", 0.5)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 7.0)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    strong_structure = float(inputs.get("strong_structure", inputs.get("strongStructure", 0.8)))

    if len(closes_5m) < MIN_SAMPLES_TO_FIRE + 1:
        return None

    deltas = compute_deltas(closes_5m, volumes_5m)
    if deltas is None or deltas["vol_delta_1h_pct"] is None or deltas["price_delta_1h_pct"] is None:
        return None

    vol_d_1h = _f(deltas["vol_delta_1h_pct"])
    px_d_1h = _f(deltas["price_delta_1h_pct"])
    vol_d_4h = deltas.get("vol_delta_4h_pct")
    px_d_4h = deltas.get("price_delta_4h_pct")

    if abs(vol_d_1h) < min_vol_delta or vol_d_1h <= 0:
        return None
    if abs(px_d_1h) < min_price_align:
        return None

    flow_direction = "LONG" if px_d_1h > 0 else "SHORT"
    if vol_d_4h is not None and _f(vol_d_4h) < 0:
        return None

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, _ = trend_structure(lows_4h, highs_4h, trend_lookback)
    if (flow_direction == "LONG" and trend_4h != "BULLISH") or (
        flow_direction == "SHORT" and trend_4h != "BEARISH"
    ):
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if (flow_direction == "LONG" and trend_1d != "BULLISH") or (
        flow_direction == "SHORT" and trend_1d != "BEARISH"
    ):
        return None

    score = 0.0
    reasons: list[str] = [
        f"VOL_DELTA_1H {vol_d_1h:+.1f}%",
        f"PRICE_DELTA_1H {px_d_1h:+.2f}%",
    ]

    abs_vol_d = abs(vol_d_1h)
    if abs_vol_d > 20:
        score += 6.0
        reasons.append("VOL_TIER_EXTREME")
    elif abs_vol_d > 10:
        score += 5.0
        reasons.append("VOL_TIER_HIGH")
    else:
        score += 4.0
        reasons.append("VOL_TIER_BASE")

    if vol_d_4h is not None:
        vol_4h_val = _f(vol_d_4h)
        if vol_4h_val >= 10:
            score += 2.0
            reasons.append(f"VOL_4H_CONFIRMS {vol_4h_val:+.1f}%")
        elif vol_4h_val < 0:
            score -= 2.0
            reasons.append(f"VOL_4H_CONTRADICTS {vol_4h_val:+.1f}%")

    abs_px_d = abs(px_d_1h)
    if abs_px_d > 2:
        score += 2.0
        reasons.append("PRICE_STRONG")
    elif abs_px_d > 1:
        score += 1.0
        reasons.append("PRICE_MODERATE")

    score += 2.0
    reasons.append(f"trend_aligned_{trend_4h.lower()}_{trend_1d.lower()}")
    if strength_1d >= strong_structure:
        score += 1.0
        reasons.append("1d_strong_structure")

    tod_mod, tod_reason = time_of_day_modifier(hour_utc)
    score += float(tod_mod)
    if tod_reason:
        reasons.append(tod_reason)

    if score < min_score:
        return None

    leverage = get_leverage_for_score(score)
    return {
        "direction": flow_direction,
        "score": round(score, 2),
        "leverage": leverage,
        "reasons": reasons,
        "vol_delta_1h_pct": round(vol_d_1h, 3),
        "vol_delta_4h_pct": round(_f(vol_d_4h), 3) if vol_d_4h is not None else None,
        "price_delta_1h_pct": round(px_d_1h, 3),
        "price_delta_4h_pct": round(_f(px_d_4h), 3) if px_d_4h is not None else None,
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
    }
