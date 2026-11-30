"""Piranha thesis math ported from Senpi — forced-flow / liquidation cascade without OI or SM."""

from __future__ import annotations

from typing import Any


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


def price_move_pct(closes: list[float], n_bars: int) -> float:
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old <= 0:
        return 0.0
    return ((new - old) / old) * 100.0


def volume_trend(volumes: list[float], lookback: int = 6) -> float:
    """Recent-half vs earlier-half average volume, percent change (Senpi piranha 5m quirk)."""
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


def oi_unwind_proxy(volumes_5m: list[float], lookback: int = 12) -> float:
    """Volume acceleration proxy for open-interest unwind (no OI in backtest)."""
    if len(volumes_5m) < lookback + 1:
        return 0.0
    recent = sum(volumes_5m[-(lookback // 2) :]) / max(lookback // 2, 1)
    prior = sum(volumes_5m[-lookback : -(lookback // 2)]) / max(lookback // 2, 1)
    if prior <= 0:
        return 0.0
    return ((recent - prior) / prior) * 100.0


def range_thin_proxy(closes_5m: list[float], highs_5m: list[float], lows_5m: list[float]) -> bool:
    """Narrow recent range vs prior bars — proxy for thin book on the move side."""
    if len(closes_5m) < 8:
        return False
    recent_ranges = [
        highs_5m[index] - lows_5m[index]
        for index in range(-4, 0)
        if highs_5m[index] > 0 and lows_5m[index] > 0
    ]
    prior_ranges = [
        highs_5m[index] - lows_5m[index]
        for index in range(-8, -4)
        if highs_5m[index] > 0 and lows_5m[index] > 0
    ]
    if not recent_ranges or not prior_ranges:
        return False
    return (sum(recent_ranges) / len(recent_ranges)) < (sum(prior_ranges) / len(prior_ranges)) * 0.85


def build_thesis(
    closes_5m: list[float],
    volumes_5m: list[float],
    highs_5m: list[float],
    lows_5m: list[float],
    closes_1h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Forced-flow thesis: violent 1h move + ongoing 5m flow + volume unwind proxy.

    Senpi open interest, order book, and smart-money gates are replaced with:
      - volume acceleration proxy for OI unwind
      - range compression proxy for thin book
      - 4h + 1d trend alignment (replacing SM aligned)
    """
    oi_drop_min = float(inputs.get("oi_drop_min_pct", inputs.get("oiDropMinPct", 3.0)))
    oi_strong = float(inputs.get("oi_drop_strong_pct", inputs.get("oiDropStrongPct", 6.0)))
    move_min = float(inputs.get("price_move_min_pct", inputs.get("priceMoveMinPct", 2.0)))
    vol_spike = float(inputs.get("vol_spike_pct", inputs.get("volSpikePct", 50.0)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 5.0)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    strong_structure = float(inputs.get("strong_structure", inputs.get("strongStructure", 0.8)))

    if len(closes_1h) < 3 or len(closes_5m) < 4:
        return None

    oi_proxy = oi_unwind_proxy(volumes_5m)
    if oi_proxy < oi_drop_min:
        return None

    move_1h = price_move_pct(closes_1h, 1)
    if abs(move_1h) < move_min:
        return None
    direction = "LONG" if move_1h > 0 else "SHORT"

    move_5m = price_move_pct(closes_5m, 1)
    if (direction == "LONG" and move_5m <= 0) or (direction == "SHORT" and move_5m >= 0):
        return None

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if trend_4h == "NEUTRAL":
        return None
    if (direction == "LONG" and trend_4h != "BULLISH") or (direction == "SHORT" and trend_4h != "BEARISH"):
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if trend_1d == "NEUTRAL":
        return None
    if (direction == "LONG" and trend_1d != "BULLISH") or (direction == "SHORT" and trend_1d != "BEARISH"):
        return None

    vol_pct = volume_trend(volumes_5m)
    thin = range_thin_proxy(closes_5m, highs_5m, lows_5m)

    score = 0.0
    reasons: list[str] = []

    score += 2.0
    reasons.append(f"oi_unwind_proxy_{oi_proxy:+.1f}%")
    if oi_proxy >= oi_strong:
        score += 1.0
        reasons.append("oi_unwind_strong")

    score += 2.0
    reasons.append(f"move_1h_{move_1h:+.2f}%")
    if abs(move_5m) >= move_min / 2:
        score += 1.0
        reasons.append(f"accel_5m_{move_5m:+.2f}%")

    if thin:
        score += 1.0
        reasons.append("range_thin_into_move")

    if vol_pct >= vol_spike:
        score += 1.0
        reasons.append(f"vol_spike_{vol_pct:+.0f}%")

    score += 1.0
    reasons.append(f"trend_aligned_4h_{strength_4h:.0%}_1d_{strength_1d:.0%}")
    if strength_4h >= strong_structure or strength_1d >= strong_structure:
        score += 1.0
        reasons.append("trend_strong_structure")

    if score < min_score:
        return None

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "oi_proxy_pct": round(oi_proxy, 3),
        "move_1h_pct": round(move_1h, 3),
        "move_5m_pct": round(move_5m, 3),
        "volume_trend_pct": round(vol_pct, 2),
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
    }
