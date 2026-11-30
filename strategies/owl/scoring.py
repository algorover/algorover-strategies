"""Owl contrarian crowding-unwind math ported from Senpi — Tier B (no SM/funding/OI)."""

from __future__ import annotations

from typing import Any


DEFAULT_LEVERAGE = 7
LEVERAGE_TIERS = [
    {"min_score": 16, "leverage": 10},
    {"min_score": 14, "leverage": 8},
    {"min_score": 12, "leverage": 7},
]


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def price_momentum(closes: list[float], n_bars: int = 1) -> float:
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old <= 0:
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


def fade_direction(crowd_direction: str) -> str:
    return "SHORT" if crowd_direction == "LONG" else "LONG"


def get_leverage_for_score(
    score: float,
    tiers: list[dict[str, float | int]] | None = None,
    max_leverage: float = 10.0,
) -> float:
    for tier in tiers or LEVERAGE_TIERS:
        if score >= float(tier["min_score"]):
            return min(float(tier["leverage"]), max_leverage)
    return min(DEFAULT_LEVERAGE, max_leverage)


def score_crowding(
    closes_1h: list[float],
    closes_4h: list[float],
    volumes_1h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    *,
    trend_lookback: int = 6,
    min_move_pct: float = 1.5,
) -> tuple[float, str | None, list[str]]:
    """Tier-B crowding proxy: 4h move extremity + trend tilt + volume concentration."""
    if len(closes_4h) < 2 or len(closes_1h) < 8:
        return 0.0, None, []

    move_4h = price_momentum(closes_4h, 1)
    abs_move = abs(move_4h)
    score = 0.0
    details: list[str] = []
    crowd_direction: str | None = None

    if abs_move >= 5.0:
        score += 4.0
        details.append(f"move_extreme_{move_4h:+.1f}%")
        crowd_direction = "LONG" if move_4h > 0 else "SHORT"
    elif abs_move >= 3.5:
        score += 3.0
        details.append(f"move_high_{move_4h:+.1f}%")
        crowd_direction = "LONG" if move_4h > 0 else "SHORT"
    elif abs_move >= min_move_pct:
        score += 2.0
        details.append(f"move_elevated_{move_4h:+.1f}%")
        crowd_direction = "LONG" if move_4h > 0 else "SHORT"
    else:
        details.append(f"move_below_floor_{move_4h:+.1f}%")
        if move_4h != 0:
            crowd_direction = "LONG" if move_4h > 0 else "SHORT"

    if len(lows_4h) >= trend_lookback and len(highs_4h) >= trend_lookback:
        trend_4h, strength = trend_structure(lows_4h, highs_4h, trend_lookback)
        if crowd_direction == "LONG" and trend_4h == "BULLISH":
            score += 3.0
            details.append(f"trend_tilted_long_{strength:.0%}")
            if strength >= 0.8:
                score += 1.0
                details.append("trend_confirms_move")
        elif crowd_direction == "SHORT" and trend_4h == "BEARISH":
            score += 3.0
            details.append(f"trend_tilted_short_{strength:.0%}")
            if strength >= 0.8:
                score += 1.0
                details.append("trend_confirms_move")
        elif trend_4h != "NEUTRAL":
            score += 1.0
            details.append(f"trend_leaning_{trend_4h.lower()}_{strength:.0%}")

    if len(volumes_1h) >= 12:
        recent = sum(volumes_1h[-3:]) / 3
        baseline = sum(volumes_1h[-12:-3]) / 9
        if baseline > 0:
            ratio = recent / baseline
            if ratio >= 1.8:
                score += 2.0
                details.append(f"volume_concentrated_{ratio:.1f}x")
            elif ratio >= 1.3:
                score += 1.0
                details.append(f"volume_moderate_{ratio:.1f}x")

    move_1h = price_momentum(closes_1h, 4)
    if crowd_direction == "LONG" and move_1h > 0.5:
        score += 1.0
        details.append(f"1h_crowd_momentum_{move_1h:+.1f}%")
    elif crowd_direction == "SHORT" and move_1h < -0.5:
        score += 1.0
        details.append(f"1h_crowd_momentum_{move_1h:+.1f}%")

    return score, crowd_direction, details


def detect_exhaustion(
    closes_1h: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    highs_1h: list[float],
    lows_1h: list[float],
    crowd_direction: str,
) -> tuple[float, list[str], float, float | None]:
    """Exhaustion signals ported from Senpi owl scoring.py (K-line inputs)."""
    if len(closes_1h) < 12 or len(closes_4h) < 6:
        return 0.0, [], 0.0, None

    score = 0.0
    signals: list[str] = []

    if len(volumes_1h) >= 8:
        recent_vol = sum(volumes_1h[-3:]) / 3
        earlier_vol = sum(volumes_1h[-8:-3]) / 5
        if earlier_vol > 0 and recent_vol < earlier_vol * 0.7:
            score += 3.0
            signals.append(f"volume_declining_{recent_vol / earlier_vol:.0%}")

    closes_4h_tail = closes_4h[-4:]
    price_change_4h = 0.0
    if len(closes_4h_tail) >= 4 and closes_4h_tail[0] > 0:
        price_change_4h = ((closes_4h_tail[-1] - closes_4h_tail[0]) / closes_4h_tail[0]) * 100.0
    if crowd_direction == "LONG" and price_change_4h < 0.5:
        score += 3.0
        signals.append(f"price_stalled_crowd_long_{price_change_4h:+.1f}%")
    elif crowd_direction == "SHORT" and price_change_4h > -0.5:
        score += 3.0
        signals.append(f"price_stalled_crowd_short_{price_change_4h:+.1f}%")

    if len(volumes_1h) >= 6 and len(closes_1h) >= 2:
        latest_vol = volumes_1h[-1]
        avg_vol = sum(volumes_1h[-6:-1]) / 5
        latest_close = closes_1h[-1]
        prev_close = closes_1h[-2]
        price_move = ((latest_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        if avg_vol > 0 and latest_vol > avg_vol * 2.0 and abs(price_move) < 1.0:
            score += 2.0
            signals.append(f"vol_spike_{latest_vol / avg_vol:.1f}x_no_follow_through")

    rsi: float | None = None
    if len(closes_4h) >= 15:
        gains, losses = [], []
        for index in range(1, len(closes_4h)):
            delta = closes_4h[index] - closes_4h[index - 1]
            gains.append(max(0.0, delta))
            losses.append(max(0.0, -delta))
        period = 14
        if len(gains) >= period:
            avg_g = sum(gains[-period:]) / period
            avg_l = sum(losses[-period:]) / period
            rsi = 100.0 - (100.0 / (1.0 + avg_g / avg_l)) if avg_l > 0 else 100.0
            if crowd_direction == "LONG" and rsi < 55:
                score += 2.0
                signals.append(f"rsi_divergence_crowd_long_rsi_{rsi:.0f}")
            elif crowd_direction == "SHORT" and rsi > 45:
                score += 2.0
                signals.append(f"rsi_divergence_crowd_short_rsi_{rsi:.0f}")

    return score, signals, price_change_4h, rsi


def build_thesis(
    closes_1h: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    highs_1h: list[float],
    lows_1h: list[float],
    inputs: dict[str, Any],
    *,
    persisted: bool,
    persistence_hours: float,
) -> dict[str, Any] | None:
    """Score crowding + exhaustion for a persisted crowd setup; emit fade direction."""
    min_crowding = float(inputs.get("min_crowding_score", 6.0))
    min_ex_score = float(inputs.get("min_exhaustion_score", 5.0))
    min_ex_signals = int(inputs.get("min_exhaustion_signals", 2))
    min_combined = float(inputs.get("min_combined_score", 12.0))
    macro_gate_pct = float(inputs.get("macro_gate_4h_pct", 3.0))
    trend_lookback = int(inputs.get("trend_lookback", 6))
    min_move_pct = float(inputs.get("min_move_4h_pct", 1.5))
    max_leverage = float(inputs.get("max_leverage", 10.0))

    if len(closes_1h) < 12 or len(closes_4h) < 6:
        return None

    move_4h = price_momentum(closes_4h, 1)
    if abs(move_4h) > macro_gate_pct:
        return None

    crowd_score, crowd_direction, crowd_details = score_crowding(
        closes_1h,
        closes_4h,
        volumes_1h,
        lows_4h,
        highs_4h,
        trend_lookback=trend_lookback,
        min_move_pct=min_move_pct,
    )
    if crowd_score < min_crowding or not crowd_direction or not persisted:
        return None

    ex_score, ex_signals, price_chg_4h, rsi = detect_exhaustion(
        closes_1h,
        volumes_1h,
        closes_4h,
        highs_1h,
        lows_1h,
        crowd_direction,
    )
    if ex_score < min_ex_score or len(ex_signals) < min_ex_signals:
        return None

    combined = crowd_score + ex_score
    if combined < min_combined:
        return None

    direction = fade_direction(crowd_direction)
    leverage = get_leverage_for_score(combined, max_leverage=max_leverage)
    reasons = list(crowd_details) + ex_signals + [f"persistence_{persistence_hours:.1f}h"]

    return {
        "direction": direction,
        "crowd_direction": crowd_direction,
        "crowding_score": crowd_score,
        "exhaustion_score": ex_score,
        "combined_score": combined,
        "persistence_hours": persistence_hours,
        "leverage": leverage,
        "move_4h_pct": round(move_4h, 3),
        "price_chg_4h": round(price_chg_4h, 3),
        "rsi_4h": round(rsi, 1) if rsi is not None else None,
        "reasons": reasons,
    }
