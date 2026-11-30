"""Grizzly thesis math ported from Senpi — 4TF structure with 1d replacing SM gate."""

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


def get_leverage(score: float, tiers: list[list[float]] | None = None, default_leverage: float = 7.0) -> float:
    for threshold, leverage in tiers or [[14.0, 10.0], [12.0, 10.0]]:
        if score >= threshold:
            return float(leverage)
    return float(default_leverage)


def all_confirmations_present(reasons: list[str]) -> tuple[bool, list[str]]:
    """Tier B: SM and funding confirmations replaced with daily trend alignment."""
    needed = {
        "4TF_ALIGNED": ("4TF_aligned",),
        "TREND_ALIGNED": ("1d_aligned_", "1D_ALIGNED"),
        "VOLUME": ("vol_",),
        "OI_ACCELERATING": ("OI_ACCELERATING_", "OI_rising_", "oi_growing_"),
    }
    missing = []
    for label, prefixes in needed.items():
        if not any(any(reason.startswith(prefix) for prefix in prefixes) for reason in reasons):
            missing.append(label)
    return (not missing), missing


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
    """Score Grizzly multi-TF conviction setup on single ETH (Tier B, no SM/funding)."""
    min_ts_4h = float(inputs.get("min_trend_strength_4h", inputs.get("minTrendStrength4h", 0.75)))
    min_mom_15m = float(inputs.get("min_mom_15m_pct", inputs.get("minMom15mPct", 0.05)))
    rsi_long_max = float(inputs.get("rsi_max_long", inputs.get("rsiMaxLong", 70.0)))
    rsi_short_min = float(inputs.get("rsi_min_short", inputs.get("rsiMinShort", 30.0)))
    strong_4h_pct = float(inputs.get("strong_4h_pct", inputs.get("strong4hPct", 2.0)))
    move_exhaustion_pct = float(inputs.get("move_exhaustion_pct", inputs.get("moveExhaustionPct", 2.5)))
    move_tiring_pct = float(inputs.get("move_tiring_pct", inputs.get("moveTiringPct", 1.5)))
    min_vol_ratio = float(inputs.get("min_vol_ratio", inputs.get("minVolRatio", 1.1)))
    vrecovery_distance_pct = float(
        inputs.get("macro_vrecovery_distance_pct", inputs.get("macroVrecoveryDistancePct", 1.25))
    )
    min_score = float(inputs.get("min_score", inputs.get("minScore", 8.0)))
    require_all = bool(inputs.get("require_all_confirmations", inputs.get("requireAllConfirmations", True)))
    quiet_start = int(inputs.get("quiet_hours_start_utc", inputs.get("quietHoursStartUtc", 0)))
    quiet_end = int(inputs.get("quiet_hours_end_utc", inputs.get("quietHoursEndUtc", 4)))
    apex_bypass = int(inputs.get("quiet_hours_apex_bypass_score", inputs.get("quietHoursApexBypassScore", 14)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))

    if len(closes_5m) < 12 or len(closes_15m) < 8 or len(closes_1h) < 24 or len(closes_4h) < 6:
        return None

    price = closes_5m[-1]

    trend_4h, ts_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if trend_4h == "NEUTRAL" or ts_4h < min_ts_4h:
        return None
    direction = "LONG" if trend_4h == "BULLISH" else "SHORT"

    trend_1h, _ = trend_structure(lows_1h[-trend_lookback:], highs_1h[-trend_lookback:], trend_lookback)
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

    if len(lows_1h) >= 24:
        highs_24h = [value for value in highs_1h[-24:] if value > 0]
        lows_24h = [value for value in lows_1h[-24:] if value > 0]
        high_24h = max(highs_24h, default=0.0)
        low_24h = min(lows_24h, default=0.0)
        if direction == "SHORT" and low_24h > 0:
            distance_from_low_pct = (price - low_24h) / low_24h * 100.0
            if distance_from_low_pct > vrecovery_distance_pct:
                return None
        if direction == "LONG" and high_24h > 0:
            distance_from_high_pct = (high_24h - price) / high_24h * 100.0
            if distance_from_high_pct > vrecovery_distance_pct:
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
    else:
        reasons.append(f"15m_{mom_15m:+.2f}%")
    if aligned_5m:
        score += 1.0
        reasons.append("4TF_aligned")

    score += 2.0
    reasons.append(f"1d_aligned_{strength_1d:.0%}")
    if strength_1d >= 0.8:
        score += 1.0
        reasons.append(f"1D_ALIGNED_{strength_1d:.0%}")

    vol_1h = volume_ratio(volumes_1h) if volumes_1h else 1.0
    if vol_1h >= min_vol_ratio:
        score += 1.0
        reasons.append(f"vol_{vol_1h:.1f}x")
    elif vol_1h < 0.7:
        score -= 1.0
        reasons.append("vol_weak")

    vt = volume_trend(volumes_1h) if volumes_1h else 0.0
    if vt > 15.0:
        score += 1.0
        reasons.append(f"vol_rising_{vt:+.0f}%")

    if len(volumes_1h) >= 6:
        vol_recent = sum(volumes_1h[-3:])
        vol_earlier = sum(volumes_1h[-6:-3])
        oi_proxy = ((vol_recent - vol_earlier) / vol_earlier * 100.0) if vol_earlier > 0 else 0.0
        if oi_proxy > 10.0:
            score += 2.0
            reasons.append(f"OI_ACCELERATING_{oi_proxy:+.1f}%")
        elif oi_proxy > 5.0:
            score += 1.0
            reasons.append(f"OI_rising_{oi_proxy:+.1f}%")
        elif oi_proxy > 2.0:
            score += 1.0
            reasons.append(f"oi_growing_{oi_proxy:+.0f}%")
        elif oi_proxy < -3.0:
            score -= 1.0
            reasons.append(f"OI_draining_{oi_proxy:+.1f}%")

    r = rsi(closes_1h)
    if direction == "LONG" and r > rsi_long_max:
        return None
    if direction == "SHORT" and r < rsi_short_min:
        return None
    if (direction == "LONG" and r < 55.0) or (direction == "SHORT" and r > 45.0):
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

    if require_all:
        ok, _missing = all_confirmations_present(reasons)
        if not ok:
            return None

    if in_quiet_hours(hour, quiet_start, quiet_end) and score < apex_bypass:
        return None

    leverage = get_leverage(score)
    tier = "apex" if score >= 14.0 else ("conviction" if score >= 12.0 else "default")

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "leverage": leverage,
        "tier": tier,
        "rsi": round(r, 1),
        "trend_4h": trend_4h,
        "trend_strength_4h": round(ts_4h, 3),
        "trend_1h": trend_1h,
        "trend_1d": trend_1d,
        "mom_5m": round(mom_5m, 3),
        "mom_15m": round(mom_15m, 3),
        "mom_4h": round(mom_4h, 3),
    }
