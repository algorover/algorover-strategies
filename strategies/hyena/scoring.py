"""Hyena risk-off SHORT hedge math ported from Senpi — Tier B (no SM/funding MCP).

Smart-money leaderboard and market-wide funding regime are replaced with
1-day/4-hour trend structure and 4-hour crowding proxies on single-asset ETH.
"""

from __future__ import annotations

from typing import Any

SM_LONG_RATIO = 58.0
SM_SHORT_RATIO = 42.0
TREND_LOOKBACK = 6


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def price_change_pct(closes: list[float], n_bars: int = 1) -> float:
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old == 0:
        return 0.0
    return ((new - old) / old) * 100.0


def downtrend_structure(
    highs: list[float],
    lookback: int = TREND_LOOKBACK,
) -> tuple[bool, float]:
    """Lower-highs => DOWNTREND confirming (Hyena gate)."""
    if len(highs) < lookback:
        return False, 0.0
    recent = highs[-lookback:]
    lower_highs = sum(1 for index in range(1, len(recent)) if recent[index] < recent[index - 1])
    total = lookback - 1
    if total <= 0:
        return False, 0.0
    if lower_highs >= total * 0.6:
        return True, lower_highs / total
    return False, 0.0


def uptrend_structure(
    lows: list[float],
    lookback: int = TREND_LOOKBACK,
) -> tuple[bool, float]:
    """Higher-lows => UPTREND confirming (contrarian long mirror)."""
    if len(lows) < lookback:
        return False, 0.0
    recent = lows[-lookback:]
    higher_lows = sum(1 for index in range(1, len(recent)) if recent[index] > recent[index - 1])
    total = lookback - 1
    if total <= 0:
        return False, 0.0
    if higher_lows >= total * 0.6:
        return True, higher_lows / total
    return False, 0.0


def trend_structure(
    lows: list[float],
    highs: list[float],
    lookback: int = TREND_LOOKBACK,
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


def crowding_regime(
    closes_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    *,
    crowded_move_pct: float = 2.0,
    lookback: int = TREND_LOOKBACK,
) -> str | None:
    """Proxy for Senpi market_get_funding_regime on single-asset ETH."""
    if len(closes_4h) < 2:
        return None
    move_4h = price_change_pct(closes_4h, 1)
    trend_1d, _ = trend_structure(lows_1d, highs_1d, lookback)
    if move_4h >= crowded_move_pct and trend_1d == "BULLISH":
        return "LONG_CROWDED"
    if move_4h <= -crowded_move_pct and trend_1d == "BEARISH":
        return "SHORT_CROWDED"
    return "NEUTRAL"


def rotation_tilt(
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    *,
    lookback: int = TREND_LOOKBACK,
) -> tuple[str, float]:
    """Replace Senpi SM lean with 1d/4h trend alignment (Bison/Dog band)."""
    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, lookback)
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, lookback)

    long_weight = 0.0
    short_weight = 0.0
    if trend_4h == "BULLISH":
        long_weight += 50.0 * strength_4h
    elif trend_4h == "BEARISH":
        short_weight += 50.0 * strength_4h
    if trend_1d == "BULLISH":
        long_weight += 50.0 * strength_1d
    elif trend_1d == "BEARISH":
        short_weight += 50.0 * strength_1d

    total = long_weight + short_weight
    if total <= 0:
        return "NEUTRAL", 50.0
    long_ratio = (long_weight / total) * 100.0
    if long_ratio > SM_LONG_RATIO:
        return "LONG", long_ratio
    if long_ratio < SM_SHORT_RATIO:
        return "SHORT", 100.0 - long_ratio
    return "NEUTRAL", 50.0


def leverage_for(base_leverage: float, lev_min: float = 1.0, lev_max: float = 5.0) -> int:
    lev = int(round(_f(base_leverage, lev_max)))
    return max(int(lev_min), min(lev, int(lev_max)))


def score_short(
    closes_4h: list[float],
    highs_4h: list[float],
    lows_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    regime: str | None,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score SHORT-eligibility (Hyena thesis) with Tier-B proxies."""
    min_sm_tilt = _f(inputs.get("sm_short_tilt_min_pct", inputs.get("smShortTiltMinPct", 55)))
    strong_sm_tilt = _f(inputs.get("sm_strong_tilt_pct", inputs.get("smStrongTiltPct", 70)))
    crowded_funding = _f(inputs.get("crowded_long_funding_threshold", inputs.get("crowdedLongFundingThreshold", 0.02)))
    lookback = int(inputs.get("trend_lookback", TREND_LOOKBACK))

    if len(closes_4h) < lookback or len(highs_4h) < lookback:
        return None

    sm_dir, sm_tilt = rotation_tilt(lows_4h, highs_4h, lows_1d, highs_1d, lookback=lookback)
    sm_dir = (sm_dir or "").upper()

    if sm_dir != "SHORT" or sm_tilt < min_sm_tilt:
        return None

    is_down, down_strength = downtrend_structure(highs_4h, lookback)
    if not is_down:
        return None

    if regime == "SHORT_CROWDED":
        return None

    score, reasons = 0, []

    if regime == "LONG_CROWDED":
        score += 3
        reasons.append("REGIME_LONG_CROWDED (crowding proxy)")
    elif regime in (None, "NEUTRAL"):
        p4h = price_change_pct(closes_4h, 1)
        if p4h > crowded_funding * 100.0:
            score += 1
            reasons.append("REGIME_FALLBACK (4h crowded-long proxy)")
        else:
            return None

    if sm_tilt >= strong_sm_tilt:
        score += 2
        reasons.append(f"ROTATION_STRONG_SHORT {sm_tilt:.0f}%")
    else:
        score += 1
        reasons.append(f"ROTATION_SHORT {sm_tilt:.0f}%")

    if down_strength >= 0.8:
        score += 2
        reasons.append(f"4H_DOWNTREND_STRONG {down_strength:.0%}")
    else:
        score += 1
        reasons.append(f"4H_DOWNTREND {down_strength:.0%}")

    p4h = price_change_pct(closes_4h, 1)
    if p4h < 0:
        score += 1
        reasons.append(f"4H_FALLING {p4h:+.1f}%")

    if p4h > crowded_funding * 100.0:
        score += 1
        reasons.append(f"MOMENTUM_PAYS_SHORT {p4h:+.2f}%")
    elif p4h < -crowded_funding * 100.0:
        score -= 1
        reasons.append(f"MOMENTUM_CROWDED_SHORT {p4h:+.2f}%")

    leverage = leverage_for(
        inputs.get("leverage", 4),
        inputs.get("leverage_min", inputs.get("leverageMin", 1)),
        inputs.get("leverage_max", inputs.get("leverageMax", 5)),
    )

    return {
        "direction": "SHORT",
        "score": score,
        "leverage": leverage,
        "reasons": reasons,
        "sm_direction": sm_dir,
        "sm_tilt_pct": round(sm_tilt, 1),
        "down_strength": round(down_strength, 3),
        "price_change_4h_pct": round(p4h, 2),
        "funding_regime": regime or "UNKNOWN",
    }


def score_long(
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    regime: str | None,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Contrarian mirror: fade crowded shorts when rotation turns long."""
    min_sm_tilt = _f(inputs.get("sm_short_tilt_min_pct", inputs.get("smShortTiltMinPct", 55)))
    strong_sm_tilt = _f(inputs.get("sm_strong_tilt_pct", inputs.get("smStrongTiltPct", 70)))
    crowded_funding = _f(inputs.get("crowded_long_funding_threshold", inputs.get("crowdedLongFundingThreshold", 0.02)))
    lookback = int(inputs.get("trend_lookback", TREND_LOOKBACK))

    if len(closes_4h) < lookback or len(lows_4h) < lookback:
        return None

    sm_dir, sm_tilt = rotation_tilt(lows_4h, highs_4h, lows_1d, highs_1d, lookback=lookback)
    sm_dir = (sm_dir or "").upper()

    if sm_dir != "LONG" or sm_tilt < min_sm_tilt:
        return None

    is_up, up_strength = uptrend_structure(lows_4h, lookback)
    if not is_up:
        return None

    if regime == "LONG_CROWDED":
        return None

    score, reasons = 0, []

    if regime == "SHORT_CROWDED":
        score += 3
        reasons.append("REGIME_SHORT_CROWDED (crowding proxy)")
    elif regime in (None, "NEUTRAL"):
        p4h = price_change_pct(closes_4h, 1)
        if p4h < -crowded_funding * 100.0:
            score += 1
            reasons.append("REGIME_FALLBACK (4h crowded-short proxy)")
        else:
            return None

    if sm_tilt >= strong_sm_tilt:
        score += 2
        reasons.append(f"ROTATION_STRONG_LONG {sm_tilt:.0f}%")
    else:
        score += 1
        reasons.append(f"ROTATION_LONG {sm_tilt:.0f}%")

    if up_strength >= 0.8:
        score += 2
        reasons.append(f"4H_UPTREND_STRONG {up_strength:.0%}")
    else:
        score += 1
        reasons.append(f"4H_UPTREND {up_strength:.0%}")

    p4h = price_change_pct(closes_4h, 1)
    if p4h > 0:
        score += 1
        reasons.append(f"4H_RISING {p4h:+.1f}%")

    if p4h < -crowded_funding * 100.0:
        score += 1
        reasons.append(f"MOMENTUM_PAYS_LONG {p4h:+.2f}%")
    elif p4h > crowded_funding * 100.0:
        score -= 1
        reasons.append(f"MOMENTUM_CROWDED_LONG {p4h:+.2f}%")

    leverage = leverage_for(
        inputs.get("leverage", 4),
        inputs.get("leverage_min", inputs.get("leverageMin", 1)),
        inputs.get("leverage_max", inputs.get("leverageMax", 5)),
    )

    return {
        "direction": "LONG",
        "score": score,
        "leverage": leverage,
        "reasons": reasons,
        "sm_direction": sm_dir,
        "sm_tilt_pct": round(sm_tilt, 1),
        "down_strength": round(up_strength, 3),
        "price_change_4h_pct": round(p4h, 2),
        "funding_regime": regime or "UNKNOWN",
    }


def build_thesis(
    closes_4h: list[float],
    highs_4h: list[float],
    lows_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Pick the best eligible Hyena thesis for this bar (bidirectional contrarian)."""
    min_score = _f(inputs.get("min_score", inputs.get("minScore", 5)))
    crowded_move = _f(inputs.get("crowded_move_pct", inputs.get("crowdedMovePct", 2.0)))
    lookback = int(inputs.get("trend_lookback", TREND_LOOKBACK))
    allow_long = bool(inputs.get("allow_long", inputs.get("allowLong", True)))
    allow_short = bool(inputs.get("allow_short", inputs.get("allowShort", True)))

    regime = crowding_regime(closes_4h, lows_1d, highs_1d, crowded_move_pct=crowded_move, lookback=lookback)

    candidates: list[dict[str, Any]] = []
    if allow_short:
        short_thesis = score_short(closes_4h, highs_4h, lows_4h, lows_1d, highs_1d, regime, inputs)
        if short_thesis and short_thesis["score"] >= min_score:
            candidates.append(short_thesis)
    if allow_long:
        long_thesis = score_long(closes_4h, lows_4h, highs_4h, lows_1d, highs_1d, regime, inputs)
        if long_thesis and long_thesis["score"] >= min_score:
            candidates.append(long_thesis)

    if not candidates:
        return None

    return max(candidates, key=lambda item: item["score"])
