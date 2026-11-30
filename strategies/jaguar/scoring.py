"""Jaguar Striker math ported from Senpi — rank-jump detector without SM feed."""

from __future__ import annotations

from typing import Any


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return default


def pct_move(closes: list[float], lookback: int = 1) -> float | None:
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


def volume_ratio(volumes: list[float], window: int = 6) -> float:
    if len(volumes) < window + 1:
        return 0.0
    recent = volumes[-1]
    avg = sum(volumes[-(window + 1) : -1]) / window
    if avg <= 0:
        return 0.0
    return recent / avg


def volume_velocity(volumes: list[float], window: int = 5) -> float:
    if len(volumes) < window:
        return 0.0
    recent = volumes[-window:]
    deltas = [recent[i + 1] - recent[i] for i in range(len(recent) - 1)]
    if not deltas:
        return 0.0
    return (sum(deltas) / len(deltas)) * 100.0


def momentum_rank(closes: list[float], lookback: int = 20) -> float:
    """Percentile rank (0–100) of latest bar move within recent history."""
    if len(closes) < lookback + 1:
        return 50.0
    moves = []
    for index in range(len(closes) - lookback, len(closes)):
        if index <= 0:
            continue
        ref = closes[index - 1]
        if ref <= 0:
            continue
        moves.append(abs((closes[index] - ref) / ref) * 100.0)
    if not moves:
        return 50.0
    latest = moves[-1]
    better = sum(1 for move in moves if move < latest)
    return (better / len(moves)) * 100.0


def build_scan_snapshot(
    move_15m: float,
    vol_ratio: float,
    momentum_rank_pct: float,
    ts_event: int,
) -> dict[str, float | int]:
    return {
        "move_15m": move_15m,
        "vol_ratio": vol_ratio,
        "momentum_rank": momentum_rank_pct,
        "ts_event": ts_event,
    }


def get_leverage_for_score(score: float, tiers: list[list[float]] | None = None) -> tuple[float, str]:
    tiers = tiers or [[10.0, 10.0], [7.0, 7.0]]
    for threshold, leverage in tiers:
        if score >= threshold:
            label = "apex" if threshold >= 10 else "conviction"
            return min(float(leverage), 10.0), label
    return 5.0, "default"


def build_striker_thesis(
    closes_15m: list[float],
    volumes_15m: list[float],
    volumes_1h: list[float],
    closes_4h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    prev_scans: list[dict[str, float | int]],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Detect violent striker jump on single ETH (Tier B, no SM leaderboard).

    Senpi rank-jump + SM contribution velocity are replaced with:
      - 15m momentum rank jump vs prior scan snapshot
      - volume ratio / velocity as flow-building proxy
      - 4h price alignment + 4h/1d trend structure gates
    """
    min_striker_move = float(inputs.get("min_striker_move_pct", inputs.get("minStrikerMovePct", 1.2)))
    min_rank_jump = float(inputs.get("min_rank_jump", inputs.get("minRankJump", 25.0)))
    min_prev_rank = float(inputs.get("min_prev_rank", inputs.get("minPrevRank", 60.0)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 5.0)))
    min_vol_ratio = float(inputs.get("min_vol_ratio", inputs.get("minVolRatio", 1.3)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    strong_structure = float(inputs.get("strong_structure", inputs.get("strongStructure", 0.8)))

    move_15m = pct_move(closes_15m, 1)
    if move_15m is None or abs(move_15m) < min_striker_move:
        return None

    direction = "LONG" if move_15m > 0 else "SHORT"

    move_4h = pct_move(closes_4h, 1)
    if move_4h is None:
        return None
    if direction == "LONG" and move_4h <= 0:
        return None
    if direction == "SHORT" and move_4h >= 0:
        return None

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

    vol_ratio_val = volume_ratio(volumes_15m, 6)
    if vol_ratio_val < min_vol_ratio:
        return None

    rank_now = momentum_rank(closes_15m, 20)
    if rank_now <= 55:
        return None

    if not prev_scans:
        return None

    latest_prev = prev_scans[-1]
    prev_rank = safe_float(latest_prev.get("momentum_rank", 50.0))
    rank_jump = rank_now - prev_rank
    prev_move = safe_float(latest_prev.get("move_15m", 0.0))

    is_immediate = rank_jump >= min_rank_jump and prev_rank >= min_prev_rank
    was_quiet = prev_rank >= 55 or abs(prev_move) < min_striker_move * 0.5
    is_first_jump = was_quiet and rank_jump >= min_rank_jump * 0.5

    if not is_immediate and not is_first_jump:
        return None
    if rank_jump < min_rank_jump * 0.5:
        return None

    vol_vel = volume_velocity(volumes_15m, 5)
    vol_vel_1h = volume_velocity(volumes_1h, 5) if len(volumes_1h) >= 5 else 0.0

    score = 0.0
    reasons: list[str] = []

    if is_first_jump:
        score += 3.0
        reasons.append(f"FIRST_JUMP rank {prev_rank:.0f}->{rank_now:.0f}")
    if is_immediate:
        score += 2.0
        reasons.append(f"IMMEDIATE_MOVER +{rank_jump:.0f}")

    if abs(vol_vel) > 10.0:
        score += 2.0
        reasons.append(f"HIGH_VELOCITY {abs(vol_vel):.1f}")

    if prev_rank >= 80.0:
        score += 1.0
        reasons.append("DEEP_CLIMBER")

    if abs(move_4h) > 3.0:
        score += 1.0
        reasons.append(f"STRONG_4H {move_4h:+.1f}%")

    if vol_ratio_val >= 2.0:
        score += 3.0
        reasons.append(f"VOL_SPIKE {vol_ratio_val:.1f}x")
    elif vol_ratio_val >= 1.5:
        score += 2.0
        reasons.append(f"VOL_BUILDING {vol_ratio_val:.1f}x")
    elif vol_ratio_val >= min_vol_ratio:
        score += 1.0
        reasons.append(f"VOL_RISING {vol_ratio_val:.1f}x")

    if vol_vel_1h > 0 and vol_vel > vol_vel_1h:
        score += 1.0
        reasons.append("ACCEL_PATTERN")

    if strength_1d >= strong_structure:
        score += 1.0
        reasons.append(f"1d_strong_{strength_1d:.0%}")

    if len(reasons) < 3 or score < min_score:
        return None

    leverage, tier = get_leverage_for_score(score)

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "leverage": leverage,
        "tier": tier,
        "move_15m_pct": round(move_15m, 2),
        "move_4h_pct": round(move_4h, 2),
        "rank_jump": round(rank_jump, 1),
        "momentum_rank": round(rank_now, 1),
        "vol_ratio": round(vol_ratio_val, 2),
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
    }
