"""Gorilla regime allocator math ported from Senpi — single-asset ETH Tier B.

Cross-asset pulse, smart-money cohorts, and leaderboard board are replaced with
1-day and 4-hour trend structure for posture and entry conviction.
"""

from __future__ import annotations

from typing import Any


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def mom(closes: list[float], n_bars: int = 1) -> float:
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old == 0:
        return 0.0
    return ((new - old) / old) * 100.0


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """('BULLISH'|'BEARISH'|'NEUTRAL', strength 0..1) over the last `lookback` bars."""
    if len(lows) < lookback or len(highs) < lookback:
        return "NEUTRAL", 0.0
    recent_lows = lows[-lookback:]
    recent_highs = highs[-lookback:]
    ups = sum(1 for index in range(1, len(recent_lows)) if recent_lows[index] > recent_lows[index - 1])
    downs = sum(1 for index in range(1, len(recent_highs)) if recent_highs[index] < recent_highs[index - 1])
    total = lookback - 1
    if ups >= total * 0.65:
        return "BULLISH", ups / total
    if downs >= total * 0.65:
        return "BEARISH", downs / total
    return "NEUTRAL", 0.5


def pulse_stance_eth(
    closes_1d: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lookback: int = 6,
) -> dict[str, Any]:
    """Single-asset pulse: classify risk_on / risk_off / mixed from ETH price action."""
    mom_1d = mom(closes_1d, 1)
    mom_4d = mom(closes_1d, 4) if len(closes_1d) >= 5 else mom_1d
    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, lookback)
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, lookback)

    bullish_signals = sum(
        [
            mom_1d > 0.5,
            mom_4d > 1.0,
            trend_4h == "BULLISH",
            trend_1d == "BULLISH",
        ]
    )
    bearish_signals = sum(
        [
            mom_1d < -0.5,
            mom_4d < -1.0,
            trend_4h == "BEARISH",
            trend_1d == "BEARISH",
        ]
    )

    if bullish_signals >= 3 and bullish_signals > bearish_signals:
        day = "risk_on"
    elif bearish_signals >= 3 and bearish_signals > bullish_signals:
        day = "risk_off"
    else:
        day = "mixed"

    dispersion = "rotation" if trend_4h == "NEUTRAL" and abs(mom_1d) > 2.0 else "broad"
    return {
        "day": day,
        "mom_1d": round(mom_1d, 2),
        "mom_4d": round(mom_4d, 2),
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
        "strength_4h": strength_4h,
        "strength_1d": strength_1d,
        "dispersion": dispersion,
    }


def _trend_lean(trend_1d: str, side: str) -> float:
    """Replace Senpi smart_lean with daily trend alignment in [-1, 1]."""
    if trend_1d == "BULLISH":
        return 1.0 if side == "LONG" else -0.5
    if trend_1d == "BEARISH":
        return 1.0 if side == "SHORT" else -0.5
    return 0.0


def build_posture(
    pulse: dict[str, Any],
    inputs: dict[str, Any],
    now: float,
) -> dict[str, Any]:
    """Map the ETH pulse read -> standing posture (single-asset regime allocator)."""
    day = pulse.get("day")
    dispersion = pulse.get("dispersion")
    trend_1d = pulse.get("trend_1d", "NEUTRAL")

    if day == "risk_on":
        stance, mode = "RISK_ON", "risk_on"
        preferred_side = "LONG"
        size = 1.0
    elif day == "risk_off":
        stance, mode = "RISK_OFF", "risk_off"
        preferred_side = "SHORT"
        size = float(inputs.get("risk_off_size_scale", inputs.get("riskOffSizeScale", 0.7)))
    else:
        stance = "ROTATION" if dispersion == "rotation" else "MIXED"
        mode = "rotation" if dispersion == "rotation" else "mixed"
        preferred_side = "LONG" if trend_1d != "BEARISH" else "SHORT"
        size = float(inputs.get("mixed_size_scale", inputs.get("mixedSizeScale", 0.6)))

    narrative = (
        f"{stance} (ETH pulse {day}: 1d {pulse.get('mom_1d', 0):+.1f}%, "
        f"4h {pulse.get('trend_4h')}, 1d {pulse.get('trend_1d')}); "
        f"preferred {preferred_side}"
    )
    return {
        "stance": stance,
        "mode": mode,
        "preferred_side": preferred_side,
        "long_ok": preferred_side == "LONG" or mode in ("rotation", "mixed"),
        "short_ok": preferred_side == "SHORT" or mode in ("rotation", "mixed"),
        "size_scale": size,
        "narrative": narrative,
        "built_at": now,
    }


def score_candidate(
    side: str,
    closes_1h: list[float],
    lows_1h: list[float],
    highs_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    trend_1d: str,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """0-10 conviction for opening in `side`. None when tape does not confirm."""
    if len(closes_1h) < 25 or len(closes_4h) < 5:
        return None

    sign = 1 if side == "LONG" else -1
    want_bull = side == "LONG"
    want = "BULLISH" if want_bull else "BEARISH"

    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, int(inputs.get("trend_lookback", 6)))
    trend_1h, _ = trend_structure(lows_1h, highs_1h, int(inputs.get("trend_lookback", 6)))
    if trend_4h != want:
        return None

    m24 = mom(closes_1h, 24)
    lean = _trend_lean(trend_1d, side) * sign

    w_t4, w_t1, w_m, w_macro = 3.0, 2.0, 3.0, 2.0
    t4_c = w_t4 * strength_4h
    t1_c = w_t1 if trend_1h == want else 0.0
    m_c = w_m * _clamp((m24 * sign) / 6.0, 0, 1)
    macro_c = w_macro * _clamp(lean, 0, 1)
    score = _clamp(10.0 * (t4_c + t1_c + m_c + macro_c) / (w_t4 + w_t1 + w_m + w_macro), 0, 10)
    return {
        "score": round(score, 2),
        "trend_4h": trend_4h,
        "mom_24h": round(m24, 2),
        "lean": round(lean, 3),
        "reasons": [f"4h {trend_4h} {strength_4h:.0%}", f"24h {m24:+.1f}%", f"1d lean {lean:+.2f}"],
    }


def band_for(score: float, inputs: dict[str, Any]) -> str | None:
    if score >= float(inputs.get("apex_score", inputs.get("apexScore", 8.5))):
        return "apex"
    if score >= float(inputs.get("good_score", inputs.get("goodScore", 7.0))):
        return "good"
    if score >= float(inputs.get("min_score", inputs.get("minScore", 6.0))):
        return "base"
    return None


def sizing_for(band: str, size_scale: float, inputs: dict[str, Any]) -> tuple[float, float]:
    lev_tiers = inputs.get("leverage_tiers", inputs.get("leverageTiers", {})) or {}
    mgn_tiers = inputs.get("margin_pct_tiers", inputs.get("marginPctTiers", {})) or {}
    lev = float(lev_tiers.get(band, 3))
    mgn = float(mgn_tiers.get(band, 10)) * float(size_scale)
    return max(1.0, lev), max(round(mgn, 2), 3.0)
