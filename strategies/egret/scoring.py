"""Egret contrarian divergence fade math ported from Senpi — Tier B (no SM leaderboard)."""

from __future__ import annotations

from typing import Any

DEFAULT_CROWDING_MIN_PCT = 70.0
DEFAULT_CROWDING_EXTREME_PCT = 80.0
DEFAULT_CONFIRM_MAX_PCT = 0.5
DEFAULT_DIVERGENCE_LOOKBACK = 4


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def price_momentum(closes: list[float], n_bars: int) -> float:
    """Percent change over the last n_bars closes."""
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old <= 0:
        return 0.0
    return ((new - old) / old) * 100.0


def calc_rsi(closes: list[float], period: int = 14) -> float:
    """RSI over trailing gains/losses (Senpi egret calc_rsi)."""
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


def infer_crowd_from_trend(
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    *,
    trend_lookback: int = 6,
    min_move_4h_pct: float = 0.8,
) -> tuple[str | None, float]:
    """Tier-B proxy for Senpi SM crowding: 4h trend tilt + aligned move magnitude."""
    if len(closes_4h) < 2:
        return None, 0.0

    trend, strength = trend_structure(lows_4h, highs_4h, trend_lookback)
    move_4h = price_momentum(closes_4h, 1)

    crowd_dir: str | None = None
    if trend == "BULLISH":
        crowd_dir = "LONG"
    elif trend == "BEARISH":
        crowd_dir = "SHORT"
    elif abs(move_4h) >= min_move_4h_pct:
        crowd_dir = "LONG" if move_4h > 0 else "SHORT"
    else:
        return None, 0.0

    crowding = 62.0
    if (crowd_dir == "LONG" and trend == "BULLISH") or (crowd_dir == "SHORT" and trend == "BEARISH"):
        crowding += strength * 28.0
    if (crowd_dir == "LONG" and move_4h > 0) or (crowd_dir == "SHORT" and move_4h < 0):
        crowding += min(abs(move_4h) * 2.5, 12.0)
    return crowd_dir, min(crowding, 95.0)


def build_thesis(
    closes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Two-gate exhausted-crowd fade: crowded side + price divergence + RSI."""
    crowd_min = float(inputs.get("crowding_min_pct", inputs.get("crowdingMinPct", DEFAULT_CROWDING_MIN_PCT)))
    crowd_extreme = float(
        inputs.get("crowding_extreme_pct", inputs.get("crowdingExtremePct", DEFAULT_CROWDING_EXTREME_PCT))
    )
    confirm_max = float(inputs.get("confirm_max_pct", inputs.get("confirmMaxPct", DEFAULT_CONFIRM_MAX_PCT)))
    lookback = int(inputs.get("divergence_lookback_hours", inputs.get("divergenceLookbackHours", DEFAULT_DIVERGENCE_LOOKBACK)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    min_move_4h_pct = float(inputs.get("min_move_4h_pct", inputs.get("minMove4hPct", 0.8)))

    sm_dir, sm_pct = infer_crowd_from_trend(
        closes_4h,
        lows_4h,
        highs_4h,
        trend_lookback=trend_lookback,
        min_move_4h_pct=min_move_4h_pct,
    )
    if sm_dir not in ("LONG", "SHORT") or sm_pct < crowd_min:
        return None
    if len(closes_1h) < 16:
        return None

    mom = price_momentum(closes_1h, lookback)
    rsi = calc_rsi(closes_1h)

    if sm_dir == "LONG":
        if mom > confirm_max:
            return None
        fade_direction = "SHORT"
    else:
        if mom < -confirm_max:
            return None
        fade_direction = "LONG"

    score = 0
    reasons: list[str] = []

    score += 2
    reasons.append(f"crowd_tilted_{sm_dir.lower()}_{sm_pct:.0f}%")
    if sm_pct >= crowd_extreme:
        score += 1
        reasons.append("crowd_ultra_concentrated")

    if (sm_dir == "LONG" and mom <= -0.5) or (sm_dir == "SHORT" and mom >= 0.5):
        score += 3
        reasons.append(f"price_diverging_{mom:+.2f}%")
    else:
        score += 2
        reasons.append(f"price_stalled_{mom:+.2f}%")

    if fade_direction == "SHORT" and rsi >= 68:
        score += 2
        reasons.append(f"rsi_overbought_{rsi:.0f}")
    elif fade_direction == "LONG" and rsi <= 32:
        score += 2
        reasons.append(f"rsi_oversold_{rsi:.0f}")
    elif (fade_direction == "SHORT" and rsi >= 60) or (fade_direction == "LONG" and rsi <= 40):
        score += 1
        reasons.append(f"rsi_stretched_{rsi:.0f}")

    return {
        "direction": fade_direction,
        "score": float(score),
        "reasons": reasons,
        "crowd_direction": sm_dir,
        "crowd_pct": sm_pct,
        "price_momentum_pct": round(mom, 3),
        "rsi": round(rsi, 1),
    }
