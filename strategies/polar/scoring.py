"""Polar thesis math ported from Senpi — 4h-led structure with 1d replacing SM gate."""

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
    """Strict higher-lows / lower-highs (Senpi polar uses > / <, not >=)."""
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


def rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for index in range(1, len(closes)):
        delta = closes[index] - closes[index - 1]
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


def get_leverage(score: float, tiers: list[list[float]] | None = None) -> float:
    for threshold, leverage in tiers or [[17.0, 10.0], [15.0, 7.0], [14.0, 5.0]]:
        if score >= threshold:
            return float(leverage)
    return 5.0


def leverage_label(score: float, tiers: list[list[float]] | None = None) -> str:
    labels = {10.0: "apex", 7.0: "conviction", 5.0: "standard"}
    tiers = tiers or [[17.0, 10.0], [15.0, 7.0], [14.0, 5.0]]
    leverage = get_leverage(score, tiers)
    if tiers and score < tiers[-1][0]:
        return "default"
    return labels.get(leverage, "default")


def in_quiet_hours(hour: int, start_utc: int, end_utc: int, apex_bypass: float, score: float) -> bool:
    if start_utc == end_utc:
        return False
    if start_utc < end_utc:
        in_window = start_utc <= hour < end_utc
    else:
        in_window = hour >= start_utc or hour < end_utc
    return in_window and score < apex_bypass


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
    """Score Polar multi-TF conviction on single ETH (Tier B, no SM/funding/BTC/OI feeds)."""
    min_ts_4h = float(inputs.get("min_trend_strength_4h", inputs.get("minTrendStrength4h", 0.75)))
    min_mom_15m = float(inputs.get("min_mom_15m_pct", inputs.get("minMom15mPct", 0.1)))
    rsi_long_max = float(inputs.get("rsi_max_long", inputs.get("rsiMaxLong", 74.0)))
    rsi_short_min = float(inputs.get("rsi_min_short", inputs.get("rsiMinShort", 26.0)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 10.0)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    quiet_start = int(inputs.get("quiet_hours_start_utc", inputs.get("quietHoursStartUtc", 0)))
    quiet_end = int(inputs.get("quiet_hours_end_utc", inputs.get("quietHoursEndUtc", 4)))
    apex_bypass = float(inputs.get("quiet_hours_apex_bypass_score", inputs.get("quietHoursApexBypassScore", 17.0)))
    leverage_tiers = inputs.get("leverage_tiers", inputs.get("leverageTiers"))

    if len(closes_5m) < 12 or len(closes_15m) < 8 or len(closes_1h) < 8 or len(closes_4h) < 6:
        return None

    trend_4h, ts_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if trend_4h == "NEUTRAL" or ts_4h < min_ts_4h:
        return None
    direction = "LONG" if trend_4h == "BULLISH" else "SHORT"

    trend_1h, _ = trend_structure(
        lows_1h[-trend_lookback:],
        highs_1h[-trend_lookback:],
        trend_lookback,
    )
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
    if aligned_5m:
        score += 1.0
        reasons.append("4TF_aligned")

    if strength_1d >= 0.8:
        score += 3.0
        reasons.append(f"1D_DOMINANT_{strength_1d:.0%}")
    elif strength_1d >= 0.67:
        score += 2.0
        reasons.append(f"1D_STRONG_{strength_1d:.0%}")
    else:
        score += 1.0
        reasons.append(f"1D_aligned_{strength_1d:.0%}")

    vol_1h = volume_ratio(volumes_1h) if volumes_1h else 1.0
    if vol_1h >= 1.5:
        score += 2.0
        reasons.append(f"vol_surge_{vol_1h:.1f}x")
    elif vol_1h >= 1.2:
        score += 1.0
        reasons.append(f"vol_{vol_1h:.1f}x")

    if len(volumes_1h) >= 6:
        vol_recent = sum(volumes_1h[-3:])
        vol_earlier = sum(volumes_1h[-6:-3])
        oi_proxy = ((vol_recent - vol_earlier) / vol_earlier * 100.0) if vol_earlier > 0 else 0.0
        if oi_proxy > 5.0:
            score += 2.0
            reasons.append(f"OI_ACCELERATING_{oi_proxy:+.1f}%")
        elif oi_proxy > 2.0:
            score += 1.0
            reasons.append(f"OI_rising_{oi_proxy:+.1f}%")
        elif oi_proxy < -3.0:
            score -= 1.0
            reasons.append(f"OI_draining_{oi_proxy:+.1f}%")

    if (direction == "LONG" and r < 55.0) or (direction == "SHORT" and r > 45.0):
        score += 1.0
        reasons.append(f"rsi_room_{r:.0f}")

    if abs(mom_4h) > 1.0:
        score += 1.0
        reasons.append(f"4h_momentum_{mom_4h:+.1f}%")

    if abs(mom_4h) >= 4.0:
        if (direction == "LONG" and mom_4h > 0) or (direction == "SHORT" and mom_4h < 0):
            score -= 2.0
            reasons.append(f"MOVE_EXHAUSTION_{mom_4h:+.1f}%")
    elif abs(mom_4h) >= 2.5:
        if (direction == "LONG" and mom_4h > 0) or (direction == "SHORT" and mom_4h < 0):
            score -= 1.0
            reasons.append(f"MOVE_TIRING_{mom_4h:+.1f}%")

    if score < min_score:
        return None

    if in_quiet_hours(hour, quiet_start, quiet_end, apex_bypass, score):
        return None

    leverage = get_leverage(score, leverage_tiers)
    tier = leverage_label(score, leverage_tiers)

    return {
        "direction": direction,
        "score": round(score, 2),
        "trend_4h": trend_4h,
        "trend_strength_4h": round(ts_4h, 3),
        "trend_1h": trend_1h,
        "trend_1d": trend_1d,
        "mom_5m": round(mom_5m, 3),
        "mom_15m": round(mom_15m, 3),
        "mom_1h": round(mom_1h, 3),
        "mom_4h": round(mom_4h, 3),
        "rsi": round(r, 1),
        "leverage": leverage,
        "tier": tier,
        "reasons": reasons,
    }
