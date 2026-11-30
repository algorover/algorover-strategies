"""Condor thesis math ported from Senpi — 3TF momentum with daily replacing SM gate."""

from __future__ import annotations

from typing import Any


def pct_move(closes: list[float], lookback: int) -> float | None:
    """Percent change over `lookback` bars back."""
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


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


LEVERAGE_TIERS = [
    {"min_score": 15, "leverage": 10, "margin_pct": 80},
    {"min_score": 13, "leverage": 10, "margin_pct": 70},
    {"min_score": 11, "leverage": 10, "margin_pct": 50},
]


def get_sizing_for_score(score: float, tiers: list[dict[str, float | int]] | None = None) -> tuple[float, float]:
    """Return (leverage, margin_pct) for the score tier."""
    for tier in tiers or LEVERAGE_TIERS:
        if score >= float(tier["min_score"]):
            return float(tier["leverage"]), float(tier["margin_pct"])
    return 10.0, 50.0


def build_thesis(
    closes_15m: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    hour: int,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score trend-continuation apex setup on a single instrument (Tier B).

    Senpi smart-money consensus and trader depth are replaced with 4h plus daily
    trend structure alignment. Price momentum on 4h, 1h, and 15m replaces SM
    leaderboard price fields.
    """
    min_score = float(inputs.get("min_score", inputs.get("minScore", 10)))
    min_4h = float(inputs.get("min_4h_magnitude", inputs.get("min4hMagnitude", 1.0)))
    min_1h = float(inputs.get("min_1h_magnitude", inputs.get("min1hMagnitude", 0.3)))
    min_15m = float(inputs.get("min_15m_velocity", inputs.get("min15mVelocity", 0.1)))
    macro_gate = float(inputs.get("macro_gate_threshold_pct", inputs.get("macroGateThresholdPct", 10.0)))
    strongly_tilted = float(inputs.get("strongly_tilted_pct", inputs.get("stronglyTiltedPct", 0.8)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))

    if len(closes_4h) < 2 or len(closes_1h) < 2 or len(closes_15m) < 2:
        return None

    p4h = pct_move(closes_4h, 1)
    p1h = pct_move(closes_1h, 1)
    c15m = pct_move(closes_15m, 1)
    if p4h is None or p1h is None or c15m is None:
        return None

    direction: str | None = None
    if p4h >= min_4h and p1h >= min_1h and c15m >= min_15m:
        direction = "LONG"
    elif p4h <= -min_4h and p1h <= -min_1h and c15m >= min_15m:
        direction = "SHORT"
    if direction is None:
        return None

    if direction == "LONG" and p4h < -macro_gate:
        return None
    if direction == "SHORT" and p4h > macro_gate:
        return None

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if (direction == "LONG" and trend_4h != "BULLISH") or (direction == "SHORT" and trend_4h != "BEARISH"):
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if (direction == "LONG" and trend_1d != "BULLISH") or (direction == "SHORT" and trend_1d != "BEARISH"):
        return None

    score = 0.0
    reasons: list[str] = []

    p4h_abs = abs(p4h)
    if p4h_abs >= 6.0:
        score += 4.0
        reasons.append(f"4H_MOMENTUM_STRONG {p4h:+.1f}%")
    elif p4h_abs >= 4.0:
        score += 3.0
        reasons.append(f"4H_MOMENTUM {p4h:+.1f}%")
    elif p4h_abs >= 2.0:
        score += 2.0
        reasons.append(f"4H_TREND_BUILDING {p4h:+.1f}%")
    else:
        score += 1.0
        reasons.append(f"4H_TREND_LIGHT {p4h:+.1f}%")

    p1h_abs = abs(p1h)
    if p1h_abs >= 1.0:
        score += 2.0
        reasons.append(f"1H_STRONG {p1h:+.2f}%")
    elif p1h_abs >= 0.5:
        score += 1.0
        reasons.append(f"1H_CONFIRMS {p1h:+.2f}%")

    if c15m >= 2.0:
        score += 2.0
        reasons.append(f"15M_SPIKE +{c15m:.2f}")
    elif c15m >= 1.0:
        score += 1.0
        reasons.append(f"15M_BUILDING +{c15m:.2f}")

    score += 3.0
    reasons.append(f"3TF_ALIGNED_{direction}")

    if strength_1d >= strongly_tilted:
        score += 4.0
        reasons.append(f"1D_STRONG_{strength_1d:.0%}")
    elif strength_1d >= 0.75:
        score += 3.0
        reasons.append(f"1D_ALIGNED_{strength_1d:.0%}")
    else:
        score += 2.0
        reasons.append(f"1D_CONFIRMS_{strength_1d:.0%}")

    if strength_4h >= 1.0:
        score += 1.0
        reasons.append(f"4H_STRUCTURE_{strength_4h:.0%}")

    if (13 <= hour <= 19) or (0 <= hour <= 5):
        score += 1.0
        reasons.append(f"PEAK_SESSION_{hour:02d}UTC")

    if score < min_score:
        return None

    leverage, margin_pct = get_sizing_for_score(score)
    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "p4h": round(p4h, 3),
        "p1h": round(p1h, 3),
        "c15m": round(c15m, 3),
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
        "leverage": leverage,
        "margin_pct": margin_pct,
    }
