"""Barnacle footprint math ported from Senpi — accumulation grind without Smart Money."""

from __future__ import annotations

from typing import Any


def window_return(closes: list[float], n_bars: int) -> float | None:
    """Percent change over the last n_bars closes."""
    if len(closes) < n_bars + 1:
        return None
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old <= 0:
        return None
    return ((new - old) / old) * 100.0


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH. Verbatim from Senpi barnacle."""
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


def volume_persistence(volumes: list[float], lookback: int = 6) -> float:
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


def deepest_dip_pct(
    closes: list[float],
    lows: list[float],
    highs: list[float],
    direction: str,
    lookback: int,
) -> float:
    """Largest adverse pullback within lookback, as positive percent."""
    if len(closes) < lookback or len(lows) < lookback or len(highs) < lookback:
        return 999.0

    window_closes = closes[-lookback:]
    window_lows = lows[-lookback:]
    window_highs = highs[-lookback:]
    worst = 0.0

    if direction == "LONG":
        peak = window_closes[0]
        for index, close in enumerate(window_closes):
            if close > peak:
                peak = close
            low = window_lows[index]
            if peak > 0 and low > 0:
                drop = (peak - low) / peak * 100.0
                worst = max(worst, drop)
    else:
        trough = window_closes[0]
        for index, close in enumerate(window_closes):
            if close > 0 and (trough <= 0 or close < trough):
                trough = close
            high = window_highs[index]
            if trough > 0 and high > 0:
                rise = (high - trough) / trough * 100.0
                worst = max(worst, rise)

    return worst


def build_thesis(
    closes_1h: list[float],
    lows_1h: list[float],
    highs_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    volumes_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score stealth-accumulation footprint on single ETH.

    Universe benchmark decoupling is replaced with absolute 4h return magnitude.
    Smart-money nudge is replaced with daily trend alignment (Tier B).
    """
    excess_bars = int(inputs.get("excess_bars", inputs.get("excessBars", 24)))
    min_excess = float(inputs.get("min_excess_pct", inputs.get("minExcessPct", 3.0)))
    min_vol_trend = float(inputs.get("min_vol_trend_pct", inputs.get("minVolTrendPct", 10.0)))
    shallow_dip_max = float(inputs.get("shallow_dip_max_pct", inputs.get("shallowDipMaxPct", 4.0)))
    dip_lookback = int(inputs.get("dip_lookback_bars", inputs.get("dipLookbackBars", excess_bars)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 5)))
    strong_structure = float(inputs.get("strong_structure", inputs.get("strongStructure", 0.8)))

    if len(closes_4h) < excess_bars + 1 or len(closes_1h) < 6:
        return None

    name_ret = window_return(closes_4h, excess_bars)
    if name_ret is None or abs(name_ret) < min_excess:
        return None

    direction = "LONG" if name_ret > 0 else "SHORT"
    excess = name_ret

    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    trend_1h, _ = trend_structure(lows_1h, highs_1h, trend_lookback)
    vol_trend = volume_persistence(volumes_4h, trend_lookback)
    dip = deepest_dip_pct(closes_4h, lows_4h, highs_4h, direction, dip_lookback)

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)

    score = 0.0
    reasons = [f"momentum_{excess:+.1f}%"]

    abs_ex = abs(excess)
    score += 2.0
    if abs_ex >= min_excess * 2:
        score += 1.0
        reasons.append(f"strong_move_{abs_ex:.1f}%")
    if abs_ex >= min_excess * 3:
        score += 1.0
        reasons.append(f"very_strong_move_{abs_ex:.1f}%")

    if vol_trend >= min_vol_trend:
        score += 2.0
        reasons.append(f"vol_persistent_{vol_trend:+.0f}%")
    elif vol_trend <= -min_vol_trend:
        score -= 1.0
        reasons.append(f"vol_fading_{vol_trend:+.0f}%")

    if dip <= shallow_dip_max:
        score += 2.0
        reasons.append(f"shallow_dip_{dip:.1f}%")
    elif dip >= shallow_dip_max * 2.5:
        score -= 1.0
        reasons.append(f"choppy_dip_{dip:.1f}%")

    if trend_4h != "NEUTRAL":
        if (direction == "LONG" and trend_4h == "BULLISH") or (direction == "SHORT" and trend_4h == "BEARISH"):
            score += 2.0
            reasons.append(f"4h_{trend_4h.lower()}_{strength_4h:.0%}")
        else:
            score -= 1.0
            reasons.append(f"4h_opposing_{trend_4h.lower()}")

    if (direction == "LONG" and trend_1h == "BULLISH") or (direction == "SHORT" and trend_1h == "BEARISH"):
        score += 1.0
        reasons.append(f"1h_confirms_{trend_1h.lower()}")

    if trend_1d != "NEUTRAL":
        if (direction == "LONG" and trend_1d == "BULLISH") or (direction == "SHORT" and trend_1d == "BEARISH"):
            score += 2.0
            reasons.append(f"1d_aligned_{strength_1d:.0%}")
            if strength_1d >= strong_structure:
                score += 1.0
                reasons.append("1d_strong_structure")
        else:
            score -= 1.0
            reasons.append(f"1d_opposing_{trend_1d.lower()}")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "excess": round(excess, 3),
        "name_ret": round(name_ret, 3),
        "trend_4h": trend_4h,
        "trend_4h_strength": round(strength_4h, 4),
        "trend_1h": trend_1h,
        "trend_1d": trend_1d,
        "vol_trend": round(vol_trend, 2),
        "deepest_dip": round(dip, 3),
    }
