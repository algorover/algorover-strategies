"""Hornet thesis math ported from Senpi — momentum scoring with daily replacing SM."""

from __future__ import annotations

from typing import Any


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH (bobcat/hornet-consistent)."""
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


def price_momentum(closes: list[float], n_bars: int = 2) -> float:
    """Percent change over the last n_bars closes."""
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old == 0:
        return 0.0
    return ((new - old) / old) * 100.0


def build_thesis(
    closes_1h: list[float],
    lows_1h: list[float],
    highs_1h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score conviction for the breadth-gate direction on a single instrument.

    Senpi sector breadth gate maps to 4h trend direction; chop band maps to 4h/1d
    disagreement. Smart-money agreement is replaced by daily trend alignment.
    Equipment sub-group bonus is omitted (single-asset).
    """
    lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 5)))
    mom_strong = float(inputs.get("mom_strong_pct", inputs.get("momStrongPct", 1.0)))
    mom_moderate = float(inputs.get("mom_moderate_pct", inputs.get("momModeratePct", 0.5)))

    if len(lows_4h) < lookback or len(highs_4h) < lookback:
        return None
    if len(lows_1h) < lookback or len(highs_1h) < lookback:
        return None
    if len(closes_1h) < lookback:
        return None

    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, lookback)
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

    trend_1h, _ = trend_structure(lows_1h, highs_1h, lookback)
    mom_1h = price_momentum(closes_1h, 2)

    score = 3.0
    reasons = [f"gate_{direction.lower()}"]

    if (direction == "LONG" and trend_4h == "BULLISH") or (direction == "SHORT" and trend_4h == "BEARISH"):
        score += 4.0
        reasons.append(f"4h_{trend_4h.lower()}_{strength_4h:.0%}")
    else:
        score -= 1.0
        reasons.append(f"4h_opposing_{trend_4h.lower()}")

    if (direction == "LONG" and trend_1h == "BULLISH") or (direction == "SHORT" and trend_1h == "BEARISH"):
        score += 1.0
        reasons.append(f"1h_confirms_{trend_1h.lower()}")

    signed = mom_1h if direction == "LONG" else -mom_1h
    if signed >= mom_strong:
        score += 2.0
        reasons.append(f"1h_strong_momentum_{mom_1h:+.2f}%")
    elif signed >= mom_moderate:
        score += 1.0
        reasons.append(f"1h_momentum_{mom_1h:+.2f}%")

    if (direction == "LONG" and trend_1d == "BULLISH") or (direction == "SHORT" and trend_1d == "BEARISH"):
        score += 2.0
        reasons.append(f"1d_aligned_{strength_1d:.0%}")
    elif trend_1d in ("BULLISH", "BEARISH"):
        score -= 2.0
        reasons.append(f"1d_opposing_{trend_1d.lower()}")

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
        "momentum_1h": round(mom_1h, 3),
    }
