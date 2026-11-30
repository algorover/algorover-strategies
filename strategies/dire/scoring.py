"""Dire thesis math ported from Senpi — 4TF alignment with 4h/1d replacing SM gate."""

from __future__ import annotations

from typing import Any


_DEFAULT_SIZING_TIERS = [
    {"min_score": 9, "leverage": 3, "margin_pct": 20.0, "label": "cautious"},
    {"min_score": 10, "leverage": 5, "margin_pct": 25.0, "label": "standard"},
    {"min_score": 11, "leverage": 7, "margin_pct": 30.0, "label": "conviction"},
    {"min_score": 12, "leverage": 10, "margin_pct": 30.0, "label": "apex"},
]


def trend_direction(closes: list[float], n: int = 5) -> tuple[str, float]:
    """Direction from last n closes (Senpi dire: +/-0.15% threshold)."""
    if not closes or len(closes) < n:
        return "FLAT", 0.0
    recent = closes[-n:]
    first = recent[0]
    last = recent[-1]
    if first <= 0:
        return "FLAT", 0.0
    pct = (last - first) / first * 100.0
    if pct > 0.15:
        return "BULLISH", pct
    if pct < -0.15:
        return "BEARISH", pct
    return "FLAT", pct


def check_4tf_alignment(
    closes_5m: list[float],
    closes_15m: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
) -> tuple[str | None, bool, dict[str, dict[str, float | str]], str]:
    """4TF hard gate: 5m/15m/1h/4h must all agree and none FLAT."""
    specs = [
        ("5m", closes_5m, 6),
        ("15m", closes_15m, 6),
        ("1h", closes_1h, 4),
        ("4h", closes_4h, 4),
    ]
    trends: dict[str, dict[str, float | str]] = {}
    for tf, closes, n in specs:
        trend, pct = trend_direction(closes, n=n)
        trends[tf] = {"trend": trend, "pct": pct}

    directions = {str(trends[tf]["trend"]) for tf in ("5m", "15m", "1h", "4h")}
    if "BULLISH" in directions and "BEARISH" not in directions and "FLAT" not in directions:
        return "LONG", True, trends, "all_bullish"
    if "BEARISH" in directions and "BULLISH" not in directions and "FLAT" not in directions:
        return "SHORT", True, trends, "all_bearish"
    return None, False, trends, f"mixed:{directions}"


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    if len(lows) < lookback or len(highs) < lookback:
        return "NEUTRAL", 0.0

    recent_lows = lows[-lookback:]
    recent_highs = highs[-lookback:]
    higher_lows = sum(
        1 for index in range(1, len(recent_lows)) if recent_lows[index] > recent_lows[index - 1]
    )
    lower_highs = sum(
        1 for index in range(1, len(recent_highs)) if recent_highs[index] < recent_highs[index - 1]
    )
    total = lookback - 1
    if higher_lows >= total * 0.6:
        return "BULLISH", higher_lows / total
    if lower_highs >= total * 0.6:
        return "BEARISH", lower_highs / total
    return "NEUTRAL", 0.0


def volume_spike_score(
    volumes_15m: list[float],
    volumes_1h: list[float],
    threshold: float = 2.5,
    strong_threshold: float = 5.0,
) -> tuple[int, str | None]:
    if not volumes_15m or not volumes_1h:
        return 0, None
    last_15m_vol = volumes_15m[-1]
    recent_1h = volumes_1h[-4:] if len(volumes_1h) >= 4 else list(volumes_1h)
    vols = [value for value in recent_1h if value > 0]
    if not vols:
        return 0, None
    avg_15m_equiv = (sum(vols) / len(vols)) / 4.0
    if avg_15m_equiv <= 0:
        return 0, None
    ratio = last_15m_vol / avg_15m_equiv
    if ratio > strong_threshold:
        return 2, f"VOL_EXTREME_{ratio:.1f}x"
    if ratio > threshold:
        return 1, f"VOL_SPIKE_{ratio:.1f}x"
    return 0, None


def volume_velocity_score(volumes_1h: list[float]) -> tuple[int, str | None]:
    """Proxy for Senpi OI velocity when open-interest feed is unavailable."""
    if len(volumes_1h) < 4:
        return 0, None
    recent = volumes_1h[-4:]
    deltas = [recent[index + 1] - recent[index] for index in range(len(recent) - 1)]
    if not deltas:
        return 0, None
    avg_delta_pct = sum(deltas) / len(deltas) / max(recent[0], 1e-9) * 100.0
    if avg_delta_pct > 5.0:
        return 2, f"OI_ACCELERATING_{avg_delta_pct:+.1f}%"
    if avg_delta_pct > 2.0:
        return 1, f"OI_rising_{avg_delta_pct:+.1f}%"
    if avg_delta_pct < -3.0:
        return -1, f"OI_draining_{avg_delta_pct:+.1f}%"
    return 0, None


def price_cleanliness_score(
    opens_5m: list[float],
    highs_5m: list[float],
    lows_5m: list[float],
    closes_5m: list[float],
    direction: str,
    max_wick_pct: float = 1.5,
    lookback_minutes: int = 30,
) -> tuple[int, str | None]:
    n = max(6, lookback_minutes // 5)
    if len(opens_5m) < n:
        return 0, None
    for index in range(-n, 0):
        open_px = opens_5m[index]
        high = highs_5m[index]
        low = lows_5m[index]
        close = closes_5m[index]
        if open_px <= 0:
            continue
        if direction == "LONG":
            wick = (min(open_px, close) - low) / open_px * 100.0
        else:
            wick = (high - max(open_px, close)) / open_px * 100.0
        if wick > max_wick_pct:
            return 0, f"DIRTY_wick_{wick:.2f}%"
    return 1, "CLEAN_PX"


def all_confirmations_present(reasons: list[str]) -> tuple[bool, list[str]]:
    needed = {
        "VOLUME": ("VOL_SPIKE", "VOL_EXTREME"),
        "OI_VELOCITY": ("OI_ACCELERATING", "OI_rising", "OI_VEL"),
        "TREND": ("TREND_ALIGNED", "TREND_STRONG", "1D_STRONG", "4H_STRONG"),
        "PRICE_CLEAN": ("CLEAN_PX",),
    }
    missing = []
    for label, prefixes in needed.items():
        if not any(any(reason.startswith(prefix) for prefix in prefixes) for reason in reasons):
            missing.append(label)
    return (not missing), missing


def in_quiet_hours(hour: int, start: int = 0, end: int = 4) -> bool:
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def resolve_sizing_tier(score: float, tiers: list[dict[str, float | int | str]] | None = None):
    tiers = tiers or _DEFAULT_SIZING_TIERS
    applicable = [tier for tier in tiers if score >= float(tier["min_score"])]
    if not applicable:
        return None
    return max(applicable, key=lambda tier: float(tier["min_score"]))


def compute_leverage(score: float, tiers: list[dict[str, float | int | str]] | None = None, max_leverage: int = 10) -> float:
    tier = resolve_sizing_tier(score, tiers)
    if tier is None:
        return 0.0
    return min(float(tier["leverage"]), float(max_leverage))


def build_thesis(
    closes_5m: list[float],
    opens_5m: list[float],
    highs_5m: list[float],
    lows_5m: list[float],
    closes_15m: list[float],
    volumes_15m: list[float],
    closes_1h: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    hour: int,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score 4TF news-momentum setup on single ETH (Tier B, no SM premium feed)."""
    min_score = float(inputs.get("min_score", inputs.get("minScore", 8.0)))
    require_all = bool(inputs.get("require_all_confirmations", inputs.get("requireAllConfirmations", True)))
    quiet_start = int(inputs.get("quiet_hours_start_utc", inputs.get("quietHoursStartUtc", 0)))
    quiet_end = int(inputs.get("quiet_hours_end_utc", inputs.get("quietHoursEndUtc", 4)))
    apex_bypass = int(inputs.get("quiet_hours_apex_bypass_score", inputs.get("quietHoursApexBypassScore", 12)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    vol_threshold = float(inputs.get("volume_spike_threshold", inputs.get("volumeSpikeThreshold", 2.5)))
    vol_strong = float(inputs.get("volume_spike_strong_threshold", inputs.get("volumeSpikeStrongThreshold", 5.0)))
    max_wick_pct = float(inputs.get("price_cleanliness_max_wick_pct", inputs.get("priceCleanlinessMaxWickPct", 1.5)))
    lookback_minutes = int(inputs.get("price_cleanliness_lookback_minutes", inputs.get("priceCleanlinessLookbackMinutes", 30)))

    direction, aligned, trends, align_detail = check_4tf_alignment(
        closes_5m,
        closes_15m,
        closes_1h,
        closes_4h,
    )
    if not aligned or direction is None:
        return None

    reasons: list[str] = [f"4TF_aligned_{direction}_{align_detail}"]
    score = 4.0

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if (direction == "LONG" and trend_4h != "BULLISH") or (direction == "SHORT" and trend_4h != "BEARISH"):
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if (direction == "LONG" and trend_1d != "BULLISH") or (direction == "SHORT" and trend_1d != "BEARISH"):
        return None

    score += 2.0
    reasons.append(f"TREND_ALIGNED_{direction}")
    if strength_1d >= 0.8:
        score += 1.0
        reasons.append(f"1D_STRONG_{strength_1d:.0%}")
    if strength_4h >= 0.8:
        score += 1.0
        reasons.append(f"4H_STRONG_{strength_4h:.0%}")

    oi_score, oi_reason = volume_velocity_score(volumes_1h)
    score += oi_score
    if oi_reason:
        reasons.append(oi_reason)

    vol_score, vol_reason = volume_spike_score(volumes_15m, volumes_1h, vol_threshold, vol_strong)
    score += vol_score
    if vol_reason:
        reasons.append(vol_reason)

    clean_score, clean_reason = price_cleanliness_score(
        opens_5m,
        highs_5m,
        lows_5m,
        closes_5m,
        direction,
        max_wick_pct=max_wick_pct,
        lookback_minutes=lookback_minutes,
    )
    score += clean_score
    if clean_reason:
        reasons.append(clean_reason)

    if score < min_score:
        return None

    if require_all:
        ok, missing = all_confirmations_present(reasons)
        if not ok:
            return None

    if in_quiet_hours(hour, quiet_start, quiet_end) and score < apex_bypass:
        return None

    tier = resolve_sizing_tier(score)
    leverage = compute_leverage(score)
    margin_pct = float(tier["margin_pct"]) if tier else 25.0
    tier_label = str(tier["label"]) if tier else "default"

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "trends": trends,
        "trend_5m": trends.get("5m", {}).get("trend"),
        "trend_15m": trends.get("15m", {}).get("trend"),
        "trend_1h": trends.get("1h", {}).get("trend"),
        "trend_4h": trends.get("4h", {}).get("trend"),
        "trend_1d": trend_1d,
        "leverage": leverage,
        "margin_pct": margin_pct,
        "tier": tier_label,
    }
