"""Stag parabolic-detection math ported from Senpi — SM gate replaced with 4h/1d trend."""

from __future__ import annotations

from typing import Any


def pct_change(closes: list[float], lookback: int) -> float | None:
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def sma(closes: list[float], period: int) -> float | None:
    if not closes or len(closes) < period:
        return None
    window = closes[-period:]
    return sum(window) / period


def is_above_sma(closes: list[float], period: int) -> bool:
    value = sma(closes, period)
    if value is None or not closes:
        return False
    return closes[-1] > value


def recent_high_bars_ago(closes: list[float], lookback: int) -> int | None:
    if not closes or len(closes) <= lookback:
        return None
    window = closes[-(lookback + 1) :]
    high_idx_in_window = max(range(len(window)), key=lambda index: window[index])
    return len(window) - 1 - high_idx_in_window


def volume_surge(
    volumes: list[float],
    recent_bars: int,
    baseline_bars: int,
    min_ratio: float,
) -> tuple[bool, float | None]:
    if not volumes or len(volumes) < baseline_bars:
        return False, None
    recent = volumes[-recent_bars:]
    baseline = volumes[-baseline_bars:]
    rmean = sum(recent) / len(recent) if recent else 0.0
    bmean = sum(baseline) / len(baseline) if baseline else 0.0
    if bmean <= 0:
        return False, None
    ratio = rmean / bmean
    return ratio >= min_ratio, ratio


def is_accelerating(short_strength_pct: float | None, long_strength_pct: float | None) -> bool:
    if short_strength_pct is None or long_strength_pct is None:
        return False
    if long_strength_pct <= 0:
        return False
    return short_strength_pct >= (long_strength_pct / 2.0)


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


def parabolic_score(
    trend_pct: float,
    accelerating: bool,
    vol_passed: bool,
    vol_ratio: float | None,
    trend_aligned: bool,
    strong_trend_pct: float,
) -> tuple[float, list[str]]:
    score = 3.0
    reasons = [f"trend_{trend_pct:+.1f}%"]
    if trend_pct >= strong_trend_pct:
        score += 2.0
        reasons.append(f"strong_{trend_pct:+.1f}%")
    if accelerating:
        score += 1.0
        reasons.append("accelerating")
    if vol_passed and vol_ratio is not None:
        if vol_ratio >= 2.0:
            score += 1.0
            reasons.append(f"vol_surge_{vol_ratio:.1f}x")
        else:
            reasons.append(f"vol_{vol_ratio:.1f}x")
    if trend_aligned:
        reasons.append("trend_aligned")
    return score, reasons


def build_thesis(
    closes: list[float],
    volumes: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """All-five-gate parabolic thesis for one instrument (Tier B).

    Senpi smart-money alignment is replaced with 4-hour plus daily bullish structure.
    """
    sma_period = int(inputs.get("sma_period", inputs.get("smaPeriod", 200)))
    trend_lb = int(inputs.get("trend_lookback_bars", inputs.get("trendLookbackBars", 42)))
    accel_lb = int(inputs.get("accel_lookback_bars", inputs.get("accelLookbackBars", 24)))
    fresh_high_lb = int(inputs.get("fresh_high_bars", inputs.get("freshHighBars", 12)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))

    if len(closes) < max(sma_period, trend_lb) + 1:
        return None

    if not is_above_sma(closes, sma_period):
        return None
    high_bars_ago = recent_high_bars_ago(closes, trend_lb)
    if high_bars_ago is None or high_bars_ago > fresh_high_lb:
        return None

    trend_pct = pct_change(closes, trend_lb)
    min_trend = float(inputs.get("min_trend_pct", inputs.get("minTrendPct", 25.0)))
    if trend_pct is None or trend_pct < min_trend:
        return None

    vol_recent = int(inputs.get("vol_recent_bars", inputs.get("volRecentBars", 6)))
    vol_base = int(inputs.get("vol_baseline_bars", inputs.get("volBaselineBars", 42)))
    vol_min = float(inputs.get("vol_surge_ratio", inputs.get("volSurgeRatio", 1.5)))
    vol_passed, vol_ratio = volume_surge(volumes, vol_recent, vol_base, vol_min)
    if not vol_passed:
        return None

    short_strength = pct_change(closes, accel_lb)
    accelerating = is_accelerating(short_strength, trend_pct)
    if not accelerating:
        return None

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, _ = trend_structure(lows_4h, highs_4h, trend_lookback)
    if trend_4h != "BULLISH":
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, _ = trend_structure(lows_1d, highs_1d, trend_lookback)
    if trend_1d != "BULLISH":
        return None

    strong_trend = float(inputs.get("strong_trend_pct", inputs.get("strongTrendPct", 40.0)))
    score, reasons = parabolic_score(
        trend_pct,
        accelerating,
        vol_passed,
        vol_ratio,
        trend_aligned=True,
        strong_trend_pct=strong_trend,
    )

    min_score = float(inputs.get("min_score", inputs.get("minScore", 5.0)))
    if score < min_score:
        return None

    return {
        "direction": "LONG",
        "score": score,
        "reasons": reasons,
        "trend_pct": round(trend_pct, 2),
        "short_strength_pct": round(short_strength, 2) if short_strength is not None else 0.0,
        "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else 0.0,
        "high_bars_ago": int(high_bars_ago),
    }
