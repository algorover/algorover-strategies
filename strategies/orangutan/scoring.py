"""Orangutan rotation-rider entry math ported from Senpi — Tier B (single ETH, no SM)."""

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


def trend_structure_closes(closes: list[float], bars: int = 6) -> tuple[str, float]:
    """Senpi close-based structure: up / down / mixed."""
    if len(closes) < bars + 1:
        return "mixed", 0.0
    window = closes[-(bars + 1) :]
    ups = sum(1 for a, b in zip(window, window[1:]) if b > a)
    strength = ups / bars
    if strength >= 0.65:
        return "up", strength
    if strength <= 0.35:
        return "down", 1.0 - strength
    return "mixed", 0.5


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Daily gate — higher lows / lower highs (Tier B SM replacement)."""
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
    return "NEUTRAL", 0.5


def daily_lean(direction: str, trend_1d: str, strength_1d: float) -> float:
    """Replace Senpi smart_lean with 1d trend alignment in [0, 1]."""
    if direction == "LONG":
        if trend_1d == "BULLISH":
            return _clamp(strength_1d, 0.0, 1.0)
        if trend_1d == "NEUTRAL":
            return 0.35
        return 0.0
    if trend_1d == "BEARISH":
        return _clamp(strength_1d, 0.0, 1.0)
    if trend_1d == "NEUTRAL":
        return 0.35
    return 0.0


def band_for(score: float, inputs: dict[str, Any]) -> str | None:
    apex = float(inputs.get("apex_score", inputs.get("apexScore", 8.5)))
    good = float(inputs.get("good_score", inputs.get("goodScore", 7.0)))
    minimum = float(inputs.get("min_score", inputs.get("minScore", 6.0)))
    if score >= apex:
        return "apex"
    if score >= good:
        return "good"
    if score >= minimum:
        return "base"
    return None


def sizing_for(band: str, size_scale: float, inputs: dict[str, Any]) -> tuple[float, float]:
    leverage_tiers = inputs.get("leverage_tiers", inputs.get("leverageTiers")) or {
        "apex": 5.0,
        "good": 4.0,
        "base": 3.0,
    }
    margin_tiers = inputs.get("margin_pct_tiers", inputs.get("marginPctTiers")) or {
        "apex": 16.0,
        "good": 12.0,
        "base": 8.0,
    }
    leverage = float(leverage_tiers.get(band, 3.0))
    margin = max(float(margin_tiers.get(band, 8.0)) * float(size_scale), 3.0)
    return leverage, margin


def score_candidate(
    direction: str,
    closes_1h: list[float],
    closes_4h: list[float],
    trend_1d: str,
    strength_1d: float,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Port Senpi score_candidate — SM lean replaced by daily trend alignment."""
    if len(closes_1h) < 8 or len(closes_4h) < 4:
        return None

    sign = 1 if direction == "LONG" else -1
    want = "up" if direction == "LONG" else "down"
    t4, s4 = trend_structure_closes(closes_4h)
    t1, _ = trend_structure_closes(closes_1h)
    if t4 != want:
        return None

    m24 = mom(closes_1h, 24)
    lean = daily_lean(direction, trend_1d, strength_1d)

    w_t4, w_t1, w_m, w_sm = 3.0, 2.0, 3.0, 2.0
    t4_c = w_t4 * s4
    t1_c = w_t1 if t1 == want else 0.0
    m_c = w_m * _clamp((m24 * sign) / 6.0, 0, 1)
    sm_c = w_sm * _clamp(lean, 0, 1)
    score = _clamp(10.0 * (t4_c + t1_c + m_c + sm_c) / (w_t4 + w_t1 + w_m + w_sm), 0, 10)

    minimum = float(inputs.get("min_score", inputs.get("minScore", 6.0)))
    if score < minimum:
        return None

    band = band_for(score, inputs)
    if band is None:
        return None

    if trend_1d in ("BULLISH", "BEARISH") and (
        (direction == "LONG" and trend_1d == "BULLISH")
        or (direction == "SHORT" and trend_1d == "BEARISH")
    ):
        size_scale = 1.0
    else:
        size_scale = float(inputs.get("mixed_size_scale", inputs.get("mixedSizeScale", 0.6)))

    leverage, margin_pct = sizing_for(band, size_scale, inputs)
    return {
        "direction": direction,
        "score": round(score, 2),
        "band": band,
        "trend4h": t4,
        "mom24h": round(m24, 2),
        "lean": round(lean, 3),
        "size_scale": size_scale,
        "leverage": leverage,
        "margin_pct": margin_pct,
        "reasons": [f"4h {t4} {s4:.0%}", f"24h {m24:+.1f}%", f"1d_lean {lean:+.2f}"],
    }


def build_thesis(
    closes_1h: list[float],
    closes_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Pick the best-scoring direction on single ETH (Tier B weekly rotation rider)."""
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    allow_short = bool(inputs.get("allow_short", inputs.get("allowShort", True)))

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)

    candidates: list[dict[str, Any]] = []
    long_thesis = score_candidate("LONG", closes_1h, closes_4h, trend_1d, strength_1d, inputs)
    if long_thesis is not None:
        candidates.append(long_thesis)
    if allow_short:
        short_thesis = score_candidate("SHORT", closes_1h, closes_4h, trend_1d, strength_1d, inputs)
        if short_thesis is not None:
            candidates.append(short_thesis)

    if not candidates:
        return None
    return max(candidates, key=lambda item: item["score"])
