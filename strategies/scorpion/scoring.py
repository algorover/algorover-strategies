"""Scorpion thesis math ported from Senpi — 4h/1d trend replaces SM gate."""

from __future__ import annotations

from typing import Any


def pct_move(closes: list[float], lookback: int) -> float | None:
    """Percent change over `lookback` bars back."""
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = 6,
) -> tuple[str, float]:
    """Higher lows = BULLISH, lower highs = BEARISH."""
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


def build_thesis(
    closes_15m: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    volumes_4h: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score Scorpion trend-following setup on a single instrument (Tier B).

    Senpi smart-money concentration and trader depth are replaced with 4-hour
    plus daily trend structure alignment. Price momentum on 4h, 1h, and 15m
    replaces SM leaderboard price fields.
    """
    min_score = float(inputs.get("min_score", inputs.get("minScoreCrypto", 8)))
    min_4h = float(inputs.get("min_4h_aligned_pct", inputs.get("min4hAlignedPctCrypto", 1.0)))
    trend_lookback = int(inputs.get("trend_lookback", 6))
    vol_ratio_threshold = float(inputs.get("vol_ratio_threshold", 1.2))
    move_4h_lookback = int(inputs.get("move_4h_lookback", 6))

    if len(closes_4h) < 2 or len(closes_1h) < 2 or len(closes_15m) < 2:
        return None

    p4h = pct_move(closes_4h, 1)
    p1h = pct_move(closes_1h, 1)
    c15m = pct_move(closes_15m, 1)
    if p4h is None or p1h is None or c15m is None:
        return None

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if trend_4h == "NEUTRAL":
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if trend_1d == "NEUTRAL":
        return None

    direction: str | None = None
    if trend_4h == "BULLISH" and trend_1d == "BULLISH" and p4h >= min_4h:
        direction = "LONG"
    elif trend_4h == "BEARISH" and trend_1d == "BEARISH" and p4h <= -min_4h:
        direction = "SHORT"
    if direction is None:
        return None

    score = 0.0
    reasons: list[str] = []

    if strength_1d >= 1.0 and strength_4h >= 1.0:
        score += 3.0
        reasons.append(f"DOMINANT_TREND 4h={strength_4h:.0%} 1d={strength_1d:.0%}")
    elif strength_1d >= 0.75 or strength_4h >= 1.0:
        score += 2.0
        reasons.append(f"STRONG_TREND 4h={strength_4h:.0%} 1d={strength_1d:.0%}")
    elif strength_1d >= 0.6 or strength_4h >= 0.75:
        score += 1.0
        reasons.append(f"TREND_PRESENT 4h={strength_4h:.0%} 1d={strength_1d:.0%}")

    big_move = 5.0
    med_move = 3.0
    p4h_abs = abs(p4h)
    if p4h_abs >= big_move:
        score += 3.0
        reasons.append(f"STRONG_TREND {p4h:+.1f}%")
    elif p4h_abs >= med_move:
        score += 2.0
        reasons.append(f"TREND {p4h:+.1f}%")
    elif p4h_abs >= min_4h:
        score += 1.0
        reasons.append(f"ALIGNED {p4h:+.1f}%")

    if c15m > 1.0:
        score += 2.0
        reasons.append(f"15M_BUILDING {c15m:+.2f}")
    elif c15m > 0.3:
        score += 1.0
        reasons.append(f"15M_FRESH {c15m:+.2f}")
    elif c15m < -0.5:
        score -= 1.0
        reasons.append(f"15M_FADING {c15m:+.2f}")

    if direction == "LONG" and p1h > 0.5:
        score += 1.0
        reasons.append(f"1H_ACCEL {p1h:+.2f}%")
    elif direction == "SHORT" and p1h < -0.5:
        score += 1.0
        reasons.append(f"1H_ACCEL {p1h:+.2f}%")

    vol_rising = False
    if len(volumes_4h) >= 12:
        recent = sum(volumes_4h[-3:]) / 3
        baseline = sum(volumes_4h[-12:-3]) / 9
        vol_rising = baseline > 0 and (recent / baseline) >= vol_ratio_threshold
    if vol_rising:
        score += 1.0
        reasons.append("DEEP_VOLUME")

    move_4h_long = pct_move(closes_4h, move_4h_lookback)
    if move_4h_long is not None and abs(move_4h_long) >= 5.0:
        if (direction == "LONG" and move_4h_long > 0) or (direction == "SHORT" and move_4h_long < 0):
            score += 1.0
            reasons.append(f"4H_CONVICTION {move_4h_long:+.1f}")

    if score < min_score:
        return None

    reasons.insert(0, f"TREND_FOLLOW ETH {direction}")
    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "p4h": round(p4h, 3),
        "p1h": round(p1h, 3),
        "c15m": round(c15m, 3),
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
    }
