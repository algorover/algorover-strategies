"""Kodiak thesis math ported from Senpi — 4h/1h/15m structure with 4h/1d replacing SM."""

from __future__ import annotations

from typing import Any


def mom(closes: list[float], n_bars: int = 1) -> float:
    """Percent change over the last n_bars."""
    if len(closes) < n_bars + 1:
        return 0.0
    cur = closes[-1]
    prev = closes[-1 - n_bars]
    if prev <= 0:
        return 0.0
    return (cur - prev) / prev * 100.0


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH (Senpi kodiak threshold 0.6)."""
    if len(lows) < lookback or len(highs) < lookback:
        return "NEUTRAL", 0.0

    recent_lows = lows[-lookback:]
    recent_highs = highs[-lookback:]
    higher_lows = sum(1 for i in range(1, len(recent_lows)) if recent_lows[i] >= recent_lows[i - 1])
    lower_highs = sum(1 for i in range(1, len(recent_highs)) if recent_highs[i] <= recent_highs[i - 1])
    total = lookback - 1
    bullish = higher_lows / total
    bearish = lower_highs / total
    if bullish >= 0.6:
        return "BULLISH", bullish
    if bearish >= 0.6:
        return "BEARISH", bearish
    return "NEUTRAL", max(bullish, bearish)


def rsi(closes: list[float], period: int = 14) -> float:
    """RSI on the most recent `period+1` closes (0–100 scale)."""
    if len(closes) < period + 1:
        return 50.0
    window = closes[-(period + 1) :]
    gains = losses = 0.0
    for i in range(1, len(window)):
        delta = window[i] - window[i - 1]
        if delta > 0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def tod_modifier(hour: int) -> tuple[int, str | None]:
    """UTC hour score delta (ported from Senpi kodiak)."""
    if 4 <= hour < 14:
        return 1, "tod_active_window"
    if hour >= 18 or hour < 2:
        return -2, "tod_chop_zone"
    return 0, None


def get_leverage(score: float, tiers: list[list[float]] | None = None) -> float:
    tiers = tiers or [[13.0, 7.0], [11.0, 6.0], [10.0, 5.0]]
    for threshold, leverage in tiers:
        if score >= threshold:
            return float(leverage)
    return float(tiers[-1][1]) if tiers else 5.0


def build_thesis(
    closes_5m: list[float],
    closes_15m: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1h: list[float],
    highs_1h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    hour: int,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score Kodiak multi-TF setup on single ETH (Tier B, no SM/funding/BTC feeds)."""
    min_ts_4h = float(inputs.get("min_trend_strength_4h", inputs.get("minTrendStrength4h", 0.75)))
    min_mom_15m = float(inputs.get("min_mom_15m_pct", inputs.get("minMom15mPct", 0.1)))
    rsi_long_max = float(inputs.get("rsi_max_long", inputs.get("rsiMaxLong", 72.0)))
    rsi_short_min = float(inputs.get("rsi_min_short", inputs.get("rsiMinShort", 28.0)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 7.0)))
    trend_lookback = int(inputs.get("trend_lookback", 6))
    strong_structure = float(inputs.get("strong_structure", 0.8))

    if len(closes_5m) < 12 or len(closes_15m) < 8 or len(closes_1h) < 8:
        return None
    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None

    trend_4h, ts_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if trend_4h == "NEUTRAL" or ts_4h < min_ts_4h:
        return None
    direction = "LONG" if trend_4h == "BULLISH" else "SHORT"

    if len(lows_1h) < trend_lookback or len(highs_1h) < trend_lookback:
        return None
    trend_1h, _ = trend_structure(lows_1h, highs_1h, trend_lookback)
    if trend_1h != trend_4h:
        return None

    mom_5m = mom(closes_5m, 1)
    mom_15m = mom(closes_15m, 1)
    mom_1h = mom(closes_1h, 2)
    mom_4h = mom(closes_4h, 1)

    if direction == "LONG" and mom_15m < min_mom_15m:
        return None
    if direction == "SHORT" and mom_15m > -min_mom_15m:
        return None

    strong_15m = abs(mom_15m) > min_mom_15m * 2
    aligned_5m = (direction == "LONG" and mom_5m > 0) or (direction == "SHORT" and mom_5m < 0)
    if not (strong_15m or aligned_5m):
        return None

    r = rsi(closes_1h)
    if direction == "LONG" and r > rsi_long_max:
        return None
    if direction == "SHORT" and r < rsi_short_min:
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if (direction == "LONG" and trend_1d != "BULLISH") or (direction == "SHORT" and trend_1d != "BEARISH"):
        return None

    score = 0.0
    reasons: list[str] = []
    score += 3.0
    reasons.append(f"4h_{trend_4h.lower()}_{ts_4h:.0%}")
    score += 2.0
    reasons.append(f"1h_confirms_{mom_1h:+.2f}%")
    if strong_15m:
        score += 1.0
        reasons.append(f"15m_strong_{mom_15m:+.2f}%")
    if aligned_5m and strong_15m:
        score += 1.0
        reasons.append("4TF_aligned")

    if strength_1d >= strong_structure:
        score += 2.0
        reasons.append(f"1D_STRONG_{strength_1d:.0%}")
    elif trend_1d == trend_4h:
        score += 1.0
        reasons.append(f"1D_aligned_{strength_1d:.0%}")

    if ts_4h >= strong_structure:
        score += 1.0
        reasons.append(f"4H_STRONG_{ts_4h:.0%}")

    if (direction == "LONG" and r < 55) or (direction == "SHORT" and r > 45):
        score += 1.0
        reasons.append(f"rsi_room_{r:.0f}")

    if (direction == "LONG" and mom_4h > 1.0) or (direction == "SHORT" and mom_4h < -1.0):
        score += 1.0
        reasons.append(f"4h_momentum_{mom_4h:+.1f}%")
    if direction == "LONG" and mom_4h > 5.0:
        score -= 2.0
        reasons.append(f"MOVE_EXHAUSTION_{mom_4h:+.1f}%")
    elif direction == "SHORT" and mom_4h < -5.0:
        score -= 2.0
        reasons.append(f"MOVE_EXHAUSTION_{mom_4h:+.1f}%")
    elif direction == "LONG" and mom_4h > 3.0:
        score -= 1.0
        reasons.append(f"MOVE_TIRING_{mom_4h:+.1f}%")
    elif direction == "SHORT" and mom_4h < -3.0:
        score -= 1.0
        reasons.append(f"MOVE_TIRING_{mom_4h:+.1f}%")

    tod_mod, tod_reason = tod_modifier(hour)
    score += tod_mod
    if tod_reason:
        reasons.append(tod_reason)

    if score < min_score:
        return None

    leverage = get_leverage(score, inputs.get("leverage_tiers"))

    return {
        "direction": direction,
        "score": round(score, 2),
        "trend_4h": trend_4h,
        "trend_strength_4h": round(ts_4h, 3),
        "trend_1h": trend_1h,
        "trend_1d": trend_1d,
        "mom_15m": round(mom_15m, 3),
        "mom_1h": round(mom_1h, 3),
        "mom_4h": round(mom_4h, 3),
        "rsi": round(r, 1),
        "leverage": leverage,
        "reasons": reasons,
    }
