"""Wolverine thesis math ported from Senpi — Tier B (no SM/funding/regime/BTC/OI)."""

from __future__ import annotations

from typing import Any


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
    """Strict inequalities (Senpi wolverine v2-quirk)."""
    if len(lows) < lookback or len(highs) < lookback:
        return "NEUTRAL", 0.0
    recent_lows = lows[-lookback:]
    recent_highs = highs[-lookback:]
    higher_lows = sum(1 for i in range(1, len(recent_lows)) if recent_lows[i] > recent_lows[i - 1])
    lower_highs = sum(1 for i in range(1, len(recent_highs)) if recent_highs[i] < recent_highs[i - 1])
    total = lookback - 1
    if higher_lows >= total * 0.6:
        return "BULLISH", higher_lows / total
    if lower_highs >= total * 0.6:
        return "BEARISH", lower_highs / total
    return "NEUTRAL", 0.0


def calc_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gains.append(max(0.0, delta))
        losses.append(max(0.0, -delta))
    avg_g = sum(gains[-period:]) / period
    avg_l = sum(losses[-period:]) / period
    if avg_l == 0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + avg_g / avg_l))


def volume_ratio(volumes: list[float], lookback: int = 10) -> float:
    if len(volumes) < lookback + 1:
        return 1.0
    baseline = volumes[-(lookback + 1) : -1]
    avg = sum(baseline) / len(baseline) if baseline else 1.0
    latest = volumes[-1]
    return latest / avg if avg > 0 else 1.0


def volume_trend(volumes: list[float]) -> float:
    if len(volumes) < 6:
        return 0.0
    recent = volumes[-3:]
    prior = volumes[-6:-3]
    avg_r = sum(recent) / max(1, len(recent))
    avg_p = sum(prior) / max(1, len(prior))
    if avg_p == 0:
        return 0.0
    return ((avg_r - avg_p) / avg_p) * 100.0


def trailing_mom_4h(closes_1h: list[float], closes_4h: list[float]) -> float:
    if len(closes_1h) >= 5:
        close_now = closes_1h[-1]
        close_4h_ago = closes_1h[-5]
        if close_4h_ago > 0:
            return ((close_now - close_4h_ago) / close_4h_ago) * 100.0
    return mom(closes_4h, 1)


def get_leverage(score: float, tiers: list[list[float]] | None = None) -> float:
    tiers = tiers or [[11.0, 5.0], [9.0, 3.0]]
    for threshold, leverage in tiers:
        if score >= threshold:
            return float(leverage)
    return float(tiers[-1][1]) if tiers else 3.0


def in_quiet_hours(hour: int, start_utc: int = 0, end_utc: int = 4) -> bool:
    start = int(start_utc)
    end = int(end_utc)
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def build_thesis(
    closes_5m: list[float],
    closes_15m: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
    lows_1h: list[float],
    highs_1h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    volumes_1h: list[float],
    hour: int,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Six-gate wolverine setup on single ETH; 1d trend replaces SM/regime/funding."""
    min_4h_structure = float(inputs.get("min_trend_strength_4h", inputs.get("min4hStructure", 0.65)))
    min_4h_magnitude = float(inputs.get("min_4h_magnitude_pct", inputs.get("min4hMagnitudePct", 1.0)))
    min_mom_15m = float(inputs.get("min_mom_15m_pct", inputs.get("minMom15mPct", 0.15)))
    rsi_long_max = float(inputs.get("rsi_max_long", inputs.get("rsiMaxLong", 72.0)))
    rsi_short_min = float(inputs.get("rsi_min_short", inputs.get("rsiMinShort", 28.0)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 7.0)))
    trend_lookback = int(inputs.get("trend_lookback", 6))
    strong_4h_pct = float(inputs.get("strong_4h_pct", 2.5))
    move_exhaustion_pct = float(inputs.get("move_exhaustion_pct", 3.5))
    move_tiring_pct = float(inputs.get("move_tiring_pct", 2.0))
    quiet_start = int(inputs.get("quiet_hours_start_utc", 0))
    quiet_end = int(inputs.get("quiet_hours_end_utc", 4))
    apex_bypass = float(inputs.get("quiet_hours_apex_bypass_score", 11.0))

    if len(closes_5m) < 12 or len(closes_15m) < 8 or len(closes_1h) < 8:
        return None
    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None

    trend_4h, ts_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if trend_4h == "NEUTRAL" or ts_4h < min_4h_structure:
        return None
    direction = "LONG" if trend_4h == "BULLISH" else "SHORT"

    if len(lows_1h) < trend_lookback or len(highs_1h) < trend_lookback:
        return None
    trend_1h, _ = trend_structure(lows_1h, highs_1h, trend_lookback)
    opposite = {"BULLISH": "BEARISH", "BEARISH": "BULLISH"}
    if trend_1h == opposite.get(trend_4h):
        return None

    mom_5m = mom(closes_5m, 1)
    mom_15m = mom(closes_15m, 1)
    mom_1h = mom(closes_1h, 2)
    mom_4h = trailing_mom_4h(closes_1h, closes_4h)

    if direction == "LONG" and mom_15m < min_mom_15m:
        return None
    if direction == "SHORT" and mom_15m > -min_mom_15m:
        return None

    strong_15m = abs(mom_15m) > min_mom_15m * 2
    aligned_5m = (direction == "LONG" and mom_5m > 0) or (direction == "SHORT" and mom_5m < 0)
    if not (strong_15m or aligned_5m):
        return None

    if abs(mom_4h) < min_4h_magnitude:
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
    if aligned_5m:
        score += 1.0
        reasons.append("4TF_aligned")

    if len(lows_1d) >= trend_lookback and len(highs_1d) >= trend_lookback:
        trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
        expected_1d = "BULLISH" if direction == "LONG" else "BEARISH"
        if trend_1d == expected_1d:
            score += 2.0
            reasons.append(f"1d_aligned_{strength_1d:.0%}")
            if strength_1d >= 0.8:
                score += 1.0
                reasons.append("1d_strongly_tilted")
        elif trend_1d != "NEUTRAL":
            return None

    vol_1h = volume_ratio(volumes_1h) if volumes_1h else 1.0
    if vol_1h >= 1.2:
        score += 1.0
        reasons.append(f"vol_{vol_1h:.1f}x")
    elif vol_1h < 0.7:
        score -= 1.0
        reasons.append("vol_weak")

    vt = volume_trend(volumes_1h) if volumes_1h else 0.0
    if vt > 15:
        score += 1.0
        reasons.append(f"vol_rising_{vt:+.0f}%")

    r = calc_rsi(closes_1h)
    if direction == "LONG" and r > rsi_long_max:
        return None
    if direction == "SHORT" and r < rsi_short_min:
        return None
    if (direction == "LONG" and r < 55) or (direction == "SHORT" and r > 45):
        score += 1.0
        reasons.append(f"rsi_room_{r:.0f}")

    if abs(mom_4h) > strong_4h_pct:
        score += 1.0
        reasons.append(f"4h_strong_{mom_4h:+.1f}%")

    if abs(mom_4h) >= move_exhaustion_pct:
        if (direction == "LONG" and mom_4h > 0) or (direction == "SHORT" and mom_4h < 0):
            score -= 2.0
            reasons.append(f"MOVE_EXHAUSTION_{mom_4h:+.1f}%")
    elif abs(mom_4h) >= move_tiring_pct:
        if (direction == "LONG" and mom_4h > 0) or (direction == "SHORT" and mom_4h < 0):
            score -= 1.0
            reasons.append(f"MOVE_TIRING_{mom_4h:+.1f}%")

    if score < min_score:
        return None

    if in_quiet_hours(hour, quiet_start, quiet_end) and score < apex_bypass:
        return None

    leverage = get_leverage(score, inputs.get("leverage_tiers"))

    return {
        "direction": direction,
        "score": round(score, 2),
        "reasons": reasons,
        "trend_4h": trend_4h,
        "trend_strength_4h": round(ts_4h, 3),
        "trend_1h": trend_1h,
        "mom_5m": round(mom_5m, 3),
        "mom_15m": round(mom_15m, 3),
        "mom_1h": round(mom_1h, 3),
        "mom_4h": round(mom_4h, 3),
        "rsi": round(r, 1),
        "vol_1h": round(vol_1h, 3),
        "leverage": leverage,
    }
