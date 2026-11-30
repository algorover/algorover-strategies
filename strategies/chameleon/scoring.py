"""Chameleon relative-value / pairs math ported from Senpi scoring.py (Tier B, no SM)."""

from __future__ import annotations

import statistics
from typing import Any


DEFAULT_LOOKBACK_BARS = 48
DEFAULT_Z_ENTRY_MIN = 2.0
DEFAULT_Z_STRONG = 3.0


def safe_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, dict):
        val = value.get("close")
        if val is None:
            val = value.get("c")
    else:
        val = value
    try:
        return float(val if val is not None else default)
    except (TypeError, ValueError):
        return default


def ratio_zscore(
    closes_a: list[float],
    closes_b: list[float],
    lookback: int,
) -> tuple[float, float, float, float] | None:
    n = min(len(closes_a), len(closes_b))
    if n < lookback:
        return None
    a = closes_a[-lookback:]
    b = closes_b[-lookback:]
    ratios = [x / y for x, y in zip(a, b) if y > 0]
    if len(ratios) < lookback:
        return None
    mean = statistics.fmean(ratios)
    std = statistics.pstdev(ratios)
    if std <= 0:
        return None
    latest = ratios[-1]
    return (latest - mean) / std, latest, mean, std


def reversion_direction(
    z: float | None,
    leg: str,
    numerator: str,
    z_entry_min: float,
) -> str | None:
    if z is None or abs(z) < z_entry_min:
        return None
    rich = z > 0
    if leg == numerator:
        return "SHORT" if rich else "LONG"
    return "LONG" if rich else "SHORT"


def volume_trend(volumes: list[float], lookback: int = 6) -> float:
    if len(volumes) < lookback:
        return 0.0
    vols = volumes[-lookback:]
    half = lookback // 2
    if half <= 0:
        return 0.0
    recent = sum(vols[-half:]) / half
    earlier = sum(vols[:half]) / half
    if earlier <= 0:
        return 0.0
    return ((recent - earlier) / earlier) * 100.0


def prune_signaled(signaled: dict[str, float], ttl: float, now: float) -> dict[str, float]:
    cutoff = now - (ttl * 4)
    return {key: ts for key, ts in signaled.items() if ts >= cutoff}


def was_recently_signaled(signaled: dict[str, float], coin: str, ttl: float, now: float) -> bool:
    last = signaled.get(coin.upper())
    if last is None:
        return False
    return (now - last) < ttl


def build_thesis(
    eth_closes: list[float],
    btc_closes: list[float],
    eth_volumes: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Build ETH/BTC ratio mean-reversion thesis for single-asset ETH trading."""
    lookback = int(inputs.get("lookback_bars", inputs.get("lookbackBars", DEFAULT_LOOKBACK_BARS)))
    z_min = float(inputs.get("z_entry_min", inputs.get("zEntryMin", DEFAULT_Z_ENTRY_MIN)))
    z_strong = float(inputs.get("z_strong", inputs.get("zStrong", DEFAULT_Z_STRONG)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 4)))
    vol_bonus_threshold = float(inputs.get("vol_bonus_threshold_pct", 10.0))
    require_turning = bool(inputs.get("require_turning", False))

    pair = {"numerator": "ETH", "denominator": "BTC", "leg": "ETH"}
    num, den, leg = pair["numerator"], pair["denominator"], pair["leg"]

    zr = ratio_zscore(eth_closes, btc_closes, lookback)
    if zr is None:
        return None
    z, ratio, mean, _std = zr
    direction = reversion_direction(z, leg, num, z_min)
    if direction is None:
        return None

    zr_prev = ratio_zscore(eth_closes[:-1], btc_closes[:-1], lookback)
    turning = bool(zr_prev and abs(z) < abs(zr_prev[0]))
    if require_turning and not turning:
        return None

    leg_vol = volume_trend(eth_volumes)

    score = 0.0
    reasons = [f"{num}/{den}_z_{z:+.2f}"]
    score += 2.0
    if abs(z) >= z_strong:
        score += 2.0
        reasons.append(f"z_extreme_{z:+.2f}")
    if turning:
        score += 1.0
        reasons.append("ratio_turning")
    if leg_vol > vol_bonus_threshold:
        score += 1.0
        reasons.append(f"vol_rising_{leg_vol:+.0f}%")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "pair": f"{num}/{den}",
        "zscore": round(z, 3),
        "ratio": round(ratio, 6),
        "ratio_mean": round(mean, 6),
        "turning": turning,
        "leg_volume_trend_pct": round(leg_vol, 2),
    }
