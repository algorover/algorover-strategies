"""Lemon contrarian fade math ported from Senpi — Tier B (no SM/funding leaderboard)."""

from __future__ import annotations

from typing import Any


DEFAULT_LEVERAGE_TIERS = [
    {"min_score": 13, "leverage": 10},
    {"min_score": 11, "leverage": 7},
    {"min_score": 9, "leverage": 5},
]
DEFAULT_LEVERAGE = 5
MAX_LEVERAGE = 10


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
    max_leverage: float = MAX_LEVERAGE,
) -> float:
    for tier in tiers or DEFAULT_LEVERAGE_TIERS:
        if score >= float(tier["min_score"]):
            return min(float(tier["leverage"]), max_leverage)
    return min(DEFAULT_LEVERAGE, max_leverage)


def crowding_intensity(
    move_4h_pct: float,
    move_1h_pct: float,
    vol_ratio: float,
    trend_4h: str,
    crowd_direction: str,
) -> tuple[float, list[str]]:
    """Tier-B proxy for Senpi SM concentration tiers (+4/+3/+2/+1)."""
    score = 0.0
    reasons: list[str] = []
    abs_move = abs(move_4h_pct)

    if abs_move >= 5.0:
        score += 4.0
        reasons.append(f"DEGEN_MOVE_{move_4h_pct:+.1f}%")
    elif abs_move >= 3.5:
        score += 3.0
        reasons.append(f"HEAVY_MOVE_{move_4h_pct:+.1f}%")
    elif abs_move >= 2.0:
        score += 2.0
        reasons.append(f"CROWDED_MOVE_{move_4h_pct:+.1f}%")
    elif abs_move >= 1.0:
        score += 1.0
        reasons.append(f"LEANING_MOVE_{move_4h_pct:+.1f}%")

    if vol_ratio >= 1.8:
        score += 1.0
        reasons.append(f"VOLUME_CROWD_{vol_ratio:.1f}x")

    if crowd_direction == "LONG" and trend_4h == "BULLISH":
        score += 1.0
        reasons.append("TREND_CONFIRMS_LONG")
    elif crowd_direction == "SHORT" and trend_4h == "BEARISH":
        score += 1.0
        reasons.append("TREND_CONFIRMS_SHORT")

    if crowd_direction == "LONG" and move_1h_pct > 0.5:
        score += 1.0
        reasons.append(f"1H_CROWD_MOM_{move_1h_pct:+.1f}%")
    elif crowd_direction == "SHORT" and move_1h_pct < -0.5:
        score += 1.0
        reasons.append(f"1H_CROWD_MOM_{move_1h_pct:+.1f}%")

    return score, reasons


def evaluate_fade(
    closes_1h: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    inputs: dict[str, Any],
    *,
    us_session: bool = False,
) -> dict[str, Any] | None:
    """Score a contrarian fade from K-line proxies (Senpi evaluate_fade adapted for Tier B)."""
    min_score = float(inputs.get("min_score", inputs.get("minScore", 9)))
    min_move_4h_pct = float(inputs.get("min_move_4h_pct", inputs.get("minMove4hPct", 1.5)))
    macro_gate = float(inputs.get("macro_gate_4h_pct", inputs.get("macroGate4hPct", 3.0)))
    per_asset_gate = float(inputs.get("per_asset_gate_4h_pct", inputs.get("perAssetGate4hPct", 5.0)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    max_leverage = float(inputs.get("max_leverage", inputs.get("maxLeverage", MAX_LEVERAGE)))

    if len(closes_1h) < 8 or len(closes_4h) < 2:
        return None

    move_4h = price_momentum(closes_4h, 1)
    if abs(move_4h) < min_move_4h_pct:
        return None

    crowd_direction = "LONG" if move_4h > 0 else "SHORT"
    fade_dir = fade_direction(crowd_direction)
    move_1h = price_momentum(closes_1h, 4)
    mom_1h = price_momentum(closes_1h, 1)
    mom_1h_prev = price_momentum(closes_1h[:-1], 1) if len(closes_1h) >= 3 else 0.0
    mom_4h_prior = price_momentum(closes_4h[:-1], 1) if len(closes_4h) >= 3 else 0.0

    vol_ratio = 1.0
    if len(volumes_1h) >= 12:
        recent = sum(volumes_1h[-3:]) / 3
        baseline = sum(volumes_1h[-12:-3]) / 9
        if baseline > 0:
            vol_ratio = recent / baseline

    trend_4h = "NEUTRAL"
    if len(lows_4h) >= trend_lookback and len(highs_4h) >= trend_lookback:
        trend_4h, _ = trend_structure(lows_4h, highs_4h, trend_lookback)

    # 15m exhaustion gate: recent 1h bar momentum must not still follow the crowd.
    if crowd_direction == "LONG" and mom_1h > 0.1:
        return None
    if crowd_direction == "SHORT" and mom_1h < -0.1:
        return None

    if abs(move_4h) > macro_gate:
        return None

    if crowd_direction == "LONG" and move_4h > per_asset_gate:
        return None
    if crowd_direction == "SHORT" and move_4h < -per_asset_gate:
        return None

    score = 0.0
    reasons: list[str] = []

    crowd_score, crowd_reasons = crowding_intensity(
        move_4h,
        move_1h,
        vol_ratio,
        trend_4h,
        crowd_direction,
    )
    score += crowd_score
    reasons.extend(crowd_reasons)

    # 15m velocity exhaustion (mom_1h proxy for contrib_15m).
    if crowd_direction == "LONG":
        exhaustion_15m = -mom_1h
    else:
        exhaustion_15m = mom_1h

    if exhaustion_15m > 2.0:
        score += 3.0
        reasons.append(f"15M_COLLAPSING_{mom_1h:+.2f}")
    elif exhaustion_15m > 0.5:
        score += 2.0
        reasons.append(f"15M_FADING_{mom_1h:+.2f}")
    elif exhaustion_15m > 0.1:
        score += 1.0
        reasons.append(f"15M_COOLING_{mom_1h:+.2f}")

    # 1h velocity fading (compare recent vs prior 1h bar).
    if crowd_direction == "LONG" and mom_1h < mom_1h_prev - 0.5:
        score += 1.0
        reasons.append(f"1H_FADING_{mom_1h:+.2f}")
    elif crowd_direction == "SHORT" and mom_1h > mom_1h_prev + 0.5:
        score += 1.0
        reasons.append(f"1H_FADING_{mom_1h:+.2f}")

    # 4h overextension in crowd direction.
    if crowd_direction == "LONG" and move_4h > 3.0:
        score += 2.0
        reasons.append(f"OVEREXTENDED_LONG_{move_4h:+.1f}%")
    elif crowd_direction == "LONG" and move_4h > 1.5:
        score += 1.0
        reasons.append(f"EXTENDED_LONG_{move_4h:+.1f}%")
    elif crowd_direction == "SHORT" and move_4h < -3.0:
        score += 2.0
        reasons.append(f"OVEREXTENDED_SHORT_{move_4h:+.1f}%")
    elif crowd_direction == "SHORT" and move_4h < -1.5:
        score += 1.0
        reasons.append(f"EXTENDED_SHORT_{move_4h:+.1f}%")

    # 1h reversing toward fade direction.
    if fade_dir == "LONG" and move_1h > 0.1:
        score += 1.0
        reasons.append(f"1H_REVERSING_{move_1h:+.2f}%")
    elif fade_dir == "SHORT" and move_1h < -0.1:
        score += 1.0
        reasons.append(f"1H_REVERSING_{move_1h:+.2f}%")

    # 4h momentum weakening (prior 4h stronger than current).
    if crowd_direction == "LONG" and move_4h < mom_4h_prior - 1.0:
        score += 1.0
        reasons.append(f"4H_MOM_WEAKENING_{move_4h:+.1f}%")
    elif crowd_direction == "SHORT" and move_4h > mom_4h_prior + 1.0:
        score += 1.0
        reasons.append(f"4H_MOM_WEAKENING_{move_4h:+.1f}%")

    if us_session:
        score += 1.0
        reasons.append("US_SESSION")

    if score < min_score:
        return None

    leverage = get_leverage_for_score(score, max_leverage=max_leverage)
    reasons.insert(0, f"contrarian_fade (crowd is {crowd_direction})")

    return {
        "direction": fade_dir,
        "crowd_direction": crowd_direction,
        "score": score,
        "leverage": leverage,
        "reasons": reasons,
        "move_4h_pct": round(move_4h, 3),
        "move_1h_pct": round(move_1h, 3),
        "mom_1h_pct": round(mom_1h, 3),
    }


def build_thesis(
    closes_1h: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    inputs: dict[str, Any],
    *,
    us_session: bool = False,
) -> dict[str, Any] | None:
    return evaluate_fade(
        closes_1h,
        volumes_1h,
        closes_4h,
        lows_4h,
        highs_4h,
        inputs,
        us_session=us_session,
    )
