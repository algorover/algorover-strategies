"""Bison thesis math ported from Senpi — 9-factor conviction scoring without Smart Money."""

from __future__ import annotations

from typing import Any


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH. Verbatim from Senpi bison scoring."""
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


def price_momentum(closes: list[float], n_bars: int = 1) -> float:
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old == 0:
        return 0.0
    return ((new - old) / old) * 100.0


def volume_trend(volumes: list[float], lookback: int = 6) -> float:
    if len(volumes) < lookback + 2:
        return 0.0
    vols = volumes[-(lookback + 2) :]
    half = lookback // 2
    recent = sum(vols[-half:]) / half if half > 0 else 1.0
    earlier = sum(vols[:half]) / half if half > 0 else 1.0
    if earlier == 0:
        return 0.0
    return ((recent - earlier) / earlier) * 100.0


def calc_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains: list[float] = []
    losses: list[float] = []
    for index in range(1, len(closes)):
        delta = closes[index] - closes[index - 1]
        gains.append(max(0.0, delta))
        losses.append(max(0.0, -delta))
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))


def margin_tier_pct(score: float, base_pct: float) -> float:
    if score >= 12:
        return base_pct * 1.5
    if score >= 10:
        return base_pct * 1.25
    return base_pct


def build_thesis(
    closes_1h: list[float],
    highs_1h: list[float],
    lows_1h: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    highs_4h: list[float],
    lows_4h: list[float],
    highs_1d: list[float],
    lows_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Build conviction thesis from multi-timeframe structure and momentum.

    Senpi Smart Money and funding gates are removed (Tier B). Daily trend
    alignment replaces the smart-money score component.
    """
    lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 11)))
    min_vol_trend = float(inputs.get("min_vol_trend_pct", inputs.get("minVolTrendPct", 10)))
    rsi_max_long = float(inputs.get("rsi_max_long", inputs.get("rsiMaxLong", 72)))
    rsi_min_short = float(inputs.get("rsi_min_short", inputs.get("rsiMinShort", 28)))

    if len(closes_1h) < 8 or len(closes_4h) < 4:
        return None
    if len(lows_4h) < lookback or len(highs_4h) < lookback:
        return None
    if len(lows_1h) < lookback or len(highs_1h) < lookback:
        return None

    trend_4h, trend_strength = trend_structure(lows_4h, highs_4h, lookback)
    trend_1h, _ = trend_structure(lows_1h, highs_1h, lookback)
    trend_1d, trend_1d_strength = trend_structure(lows_1d, highs_1d, lookback) if len(lows_1d) >= lookback else ("NEUTRAL", 0.0)
    mom_1h = price_momentum(closes_1h, 2)

    direction: str | None = None
    direction_source: str | None = None
    if trend_4h == "BULLISH":
        direction = "LONG"
        direction_source = "4h_trend"
    elif trend_4h == "BEARISH":
        direction = "SHORT"
        direction_source = "4h_trend"
    elif trend_1d == "BULLISH":
        direction = "LONG"
        direction_source = "1d_trend"
    elif trend_1d == "BEARISH":
        direction = "SHORT"
        direction_source = "1d_trend"
    elif mom_1h > 0.5:
        direction = "LONG"
        direction_source = "1h_momentum"
    elif mom_1h < -0.5:
        direction = "SHORT"
        direction_source = "1h_momentum"

    if direction is None:
        return None

    score = 0.0
    reasons: list[str] = []

    if trend_4h != "NEUTRAL":
        if (direction == "LONG" and trend_4h == "BULLISH") or (direction == "SHORT" and trend_4h == "BEARISH"):
            score += 3.0
            reasons.append(f"4h_{trend_4h.lower()}_{trend_strength:.0%}")
        else:
            score -= 1.0
            reasons.append(f"4h_opposing_{trend_4h.lower()}")

    if trend_1h != "NEUTRAL":
        if (direction == "LONG" and trend_1h == "BULLISH") or (direction == "SHORT" and trend_1h == "BEARISH"):
            score += 2.0
            reasons.append(f"1h_confirms_{trend_1h.lower()}")
        else:
            score -= 1.0
            reasons.append(f"1h_opposing_{trend_1h.lower()}")

    if direction == "LONG":
        if mom_1h >= 1.0:
            score += 2.0
            reasons.append(f"1h_strong_momentum_{mom_1h:+.2f}%")
        elif mom_1h >= 0.5:
            score += 1.0
            reasons.append(f"1h_momentum_{mom_1h:+.2f}%")
        elif mom_1h < -0.5:
            score -= 1.0
            reasons.append(f"1h_counter_momentum_{mom_1h:+.2f}%")
    else:
        if mom_1h <= -1.0:
            score += 2.0
            reasons.append(f"1h_strong_momentum_{mom_1h:+.2f}%")
        elif mom_1h <= -0.5:
            score += 1.0
            reasons.append(f"1h_momentum_{mom_1h:+.2f}%")
        elif mom_1h > 0.5:
            score -= 1.0
            reasons.append(f"1h_counter_momentum_{mom_1h:+.2f}%")

    if trend_1d == direction:
        score += 2.0
        reasons.append(f"1d_aligned_{trend_1d_strength:.0%}")
    elif trend_1d != "NEUTRAL" and trend_1d != direction:
        score -= 2.0
        reasons.append(f"1d_opposing_{trend_1d.lower()}")

    vol_1h = volume_trend(volumes_1h, lookback)
    if vol_1h > min_vol_trend:
        score += 1.0
        reasons.append(f"vol_rising_{vol_1h:+.0f}%")

    vol_recent = sum(volumes_1h[-3:]) if len(volumes_1h) >= 3 else 0.0
    vol_earlier = sum(volumes_1h[-6:-3]) if len(volumes_1h) >= 6 else 0.0
    oi_proxy = ((vol_recent - vol_earlier) / vol_earlier * 100.0) if vol_earlier > 0 else 0.0
    if oi_proxy > 10.0:
        score += 1.0
        reasons.append(f"oi_growing_{oi_proxy:+.0f}%")

    rsi = calc_rsi(closes_1h)
    if direction == "LONG" and rsi > rsi_max_long:
        score -= 1.0
        reasons.append(f"rsi_overbought_{rsi:.0f}")
    elif direction == "SHORT" and rsi < rsi_min_short:
        score -= 1.0
        reasons.append(f"rsi_oversold_{rsi:.0f}")
    elif (direction == "LONG" and rsi < 55.0) or (direction == "SHORT" and rsi > 45.0):
        score += 1.0
        reasons.append(f"rsi_room_{rsi:.0f}")

    mom_4h = price_momentum(closes_4h, 1)
    if abs(mom_4h) > 1.5:
        if (direction == "LONG" and mom_4h > 0) or (direction == "SHORT" and mom_4h < 0):
            score += 1.0
            reasons.append(f"4h_momentum_{mom_4h:+.1f}%")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "direction_source": direction_source,
        "trend_4h": trend_4h,
        "trend_1h": trend_1h,
        "trend_1d": trend_1d,
        "momentum_1h": round(mom_1h, 3),
        "momentum_4h": round(mom_4h, 3),
        "rsi": round(rsi, 1),
        "volume_trend": round(vol_1h, 2),
        "oi_proxy": round(oi_proxy, 2),
    }
