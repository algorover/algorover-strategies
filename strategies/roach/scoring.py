"""Roach Striker math ported from Senpi — rank-jump sniper without SM feed."""

from __future__ import annotations

from typing import Any


STRIKER_MIN_SCORE = 10
STRIKER_MIN_REASONS = 4
STRIKER_MIN_RANK_JUMP = 15
STRIKER_MIN_PREV_RANK = 25
STRIKER_MIN_VELOCITY_OVERRIDE = 15
STRIKER_MIN_VELOCITY_FLOOR = 0.0
STRIKER_MIN_VOL_RATIO = 1.5
STRIKER_MIN_CC_15M = 0.1
STRIKER_MIN_PRICE_1H_ALIGN_PCT = 0.1
TOP_RANK_CUTOFF = 10
DEFAULT_LEVERAGE = 7
MARGIN_PCT = 25.0


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def check_4h_alignment(direction: str, price_chg_4h: float) -> bool:
    if direction == "LONG" and price_chg_4h < 0:
        return False
    if direction == "SHORT" and price_chg_4h > 0:
        return False
    return True


def time_of_day_modifier(hour_utc: int) -> tuple[int, str | None]:
    """Roach UTC session modifier (ported from Senpi scoring.py)."""
    if 4 <= hour_utc < 14:
        return 1, "time_bonus_optimal_window"
    if hour_utc >= 18 or hour_utc < 2:
        return -2, "time_penalty_chop_zone"
    return 0, None


def synthetic_momentum_rank(p1h: float, p4h: float, direction: str) -> int:
    """Map aligned momentum to a 1-50 rank (1 = strongest burst)."""
    if direction == "LONG":
        score = p1h + 0.3 * p4h
    else:
        score = -p1h - 0.3 * p4h
    return int(max(1, min(50, round(25.0 - score * 7.0))))


def pct_move(closes: list[float], lookback: int) -> float | None:
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def volume_ratio(volumes: list[float], lookback: int = 6) -> tuple[float, bool]:
    """Latest hour volume vs trailing baseline (Senpi check_asset_volume style)."""
    if len(volumes) < lookback:
        return 0.0, False
    vols = volumes[-lookback:]
    avg_vol = sum(vols[:-1]) / len(vols[:-1]) if len(vols) > 1 else 1.0
    latest_vol = vols[-1]
    ratio = latest_vol / avg_vol if avg_vol > 0 else 0.0
    return ratio, ratio >= STRIKER_MIN_VOL_RATIO


def score_market(
    market: dict[str, Any],
    latest_prev: dict[str, Any] | None,
    oldest_available: dict[str, Any] | None,
    prev_top50_tokens: set[tuple[str, str]],
    recent_contribs: list[float],
    hour_utc: int,
    inputs: dict[str, Any] | None = None,
) -> tuple[float, list[str], dict[str, Any]] | None:
    """Score a normalized market for Roach FIRST_JUMP / IMMEDIATE_MOVER."""
    inputs = inputs or {}
    min_score = float(inputs.get("min_score", inputs.get("minScore", STRIKER_MIN_SCORE)))
    min_reasons = int(inputs.get("min_reasons", inputs.get("minReasons", STRIKER_MIN_REASONS)))
    min_rank_jump = int(inputs.get("min_rank_jump", inputs.get("minRankJump", STRIKER_MIN_RANK_JUMP)))
    min_prev_rank = int(inputs.get("min_prev_rank", inputs.get("minPrevRank", STRIKER_MIN_PREV_RANK)))
    min_velocity_override = float(
        inputs.get("min_velocity_override", inputs.get("minVelocityOverride", STRIKER_MIN_VELOCITY_OVERRIDE))
    )
    min_velocity_floor = float(
        inputs.get("min_velocity_floor", inputs.get("minVelocityFloor", STRIKER_MIN_VELOCITY_FLOOR))
    )
    use_top_rank_cutoff = bool(inputs.get("use_top_rank_cutoff", inputs.get("useTopRankCutoff", False)))
    min_cc_15m = float(inputs.get("min_cc_15m", inputs.get("minCc15m", STRIKER_MIN_CC_15M)))
    min_price_1h_align = float(
        inputs.get("min_price_1h_align_pct", inputs.get("minPrice1hAlignPct", STRIKER_MIN_PRICE_1H_ALIGN_PCT))
    )
    top_rank_cutoff = int(inputs.get("top_rank_cutoff", inputs.get("topRankCutoff", TOP_RANK_CUTOFF)))

    token = market["token"]
    dex = market.get("dex", "")
    current_rank = int(market["rank"])
    direction = market["direction"]
    current_contrib = safe_float(market["contribution"])

    if use_top_rank_cutoff and current_rank <= top_rank_cutoff:
        return None
    if not check_4h_alignment(direction, safe_float(market.get("price_chg_4h", 0))):
        return None
    if latest_prev is None:
        return None

    prev_market = latest_prev
    if int(prev_market["rank"]) <= top_rank_cutoff:
        return None
    old_market = oldest_available
    rank_jump = int(prev_market["rank"]) - current_rank

    is_first_jump = False
    is_immediate = False
    is_contrib_explosion = False
    reasons: list[str] = []

    if rank_jump >= 10 and int(prev_market["rank"]) >= min_prev_rank:
        is_immediate = True
        reasons.append(f"IMMEDIATE_MOVER +{rank_jump} from #{prev_market['rank']}")

    was_in_prev = (token, dex) in prev_top50_tokens
    if not was_in_prev or int(prev_market["rank"]) >= 30:
        is_first_jump = True
        reasons.append(f"FIRST_JUMP #{prev_market['rank']}->#{current_rank}")

    if safe_float(prev_market["contribution"]) > 0:
        contrib_ratio = current_contrib / safe_float(prev_market["contribution"])
        if contrib_ratio >= 3.0:
            is_contrib_explosion = True
            reasons.append(f"CONTRIB_EXPLOSION {contrib_ratio:.1f}x")

    if not is_first_jump and not is_immediate:
        return None

    contrib_velocity = 0.0
    if len(recent_contribs) >= 2:
        deltas = [recent_contribs[i + 1] - recent_contribs[i] for i in range(len(recent_contribs) - 1)]
        contrib_velocity = sum(deltas) / len(deltas) * 100.0

    abs_velocity = abs(contrib_velocity)
    if rank_jump < min_rank_jump and abs_velocity < min_velocity_override:
        return None

    if min_velocity_floor > 0 and abs_velocity < min_velocity_floor:
        if not (is_first_jump and contrib_velocity > 0):
            return None

    score = 0.0
    if is_first_jump:
        score += 3.0
    if is_immediate:
        score += 2.0
    if is_contrib_explosion:
        score += 2.0
    if abs_velocity > 10:
        score += 2.0
        reasons.append(f"HIGH_VELOCITY {abs_velocity:.1f}")
    if int(prev_market["rank"]) >= 40:
        score += 1.0
        reasons.append("DEEP_CLIMBER")
    if old_market:
        total_climb = int(old_market["rank"]) - current_rank
        if total_climb >= 10:
            score += 1.0
            reasons.append(f"CLIMBING +{total_climb} over scans")

    tod_mod, tod_reason = time_of_day_modifier(hour_utc)
    score += float(tod_mod)
    if tod_reason:
        reasons.append(tod_reason)

    if score < min_score or len(reasons) < min_reasons:
        return None

    cc_15m = safe_float(market.get("cc_15m", 0))
    if direction == "LONG" and cc_15m < min_cc_15m:
        return None
    if direction == "SHORT" and cc_15m > -min_cc_15m:
        return None

    p1h = safe_float(market.get("price_chg_1h", 0))
    if direction == "LONG" and p1h < min_price_1h_align:
        return None
    if direction == "SHORT" and p1h > -min_price_1h_align:
        return None
    reasons.append(f"1H_CONFIRMS {p1h:+.2f}%")

    meta = {
        "mode": "STRIKER",
        "currentRank": current_rank,
        "prevRank": int(prev_market["rank"]),
        "rankJump": rank_jump,
        "isFirstJump": is_first_jump,
        "isImmediate": is_immediate,
        "isContribExplosion": is_contrib_explosion,
        "contribVelocity": round(contrib_velocity, 4),
        "contribution": round(current_contrib * 100, 3),
        "traders": int(market.get("traders", 0)),
        "priceChg4h": safe_float(market.get("price_chg_4h", 0)),
        "priceChg1h": p1h,
        "cc15m": cc_15m,
    }
    return score, reasons, meta


def build_market_snapshot(
    token: str,
    closes_1h: list[float],
    closes_4h: list[float],
    closes_15m: list[float],
) -> dict[str, Any] | None:
    """Build a normalized market dict from price series (SM leaderboard replacement)."""
    p4h = pct_move(closes_4h, 1)
    c15m = pct_move(closes_15m, 1)
    if p4h is None or c15m is None or not closes_1h or not closes_15m:
        return None

    anchor = closes_1h[-1]
    latest = closes_15m[-1]
    if anchor <= 0:
        return None
    p1h = ((latest - anchor) / anchor) * 100.0

    direction = "LONG" if p1h > 0 else "SHORT"
    contribution = abs(p1h) / 100.0
    rank = synthetic_momentum_rank(p1h, p4h, direction)
    return {
        "token": token,
        "dex": "",
        "rank": rank,
        "direction": direction,
        "contribution": contribution,
        "traders": 1,
        "price_chg_4h": p4h,
        "price_chg_1h": p1h,
        "cc_15m": c15m,
    }


def build_thesis(
    closes_1h: list[float],
    closes_4h: list[float],
    closes_15m: list[float],
    volumes_1h: list[float],
    scan_history: list[dict[str, Any]],
    hour_utc: int,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Evaluate Roach striker thesis on single ETH using momentum rank history."""
    token = str(inputs.get("token", "ETH"))
    min_vol_ratio = float(inputs.get("min_vol_ratio", inputs.get("minVolRatio", STRIKER_MIN_VOL_RATIO)))

    market = build_market_snapshot(token, closes_1h, closes_4h, closes_15m)
    if market is None:
        return None

    if not scan_history:
        return None

    latest_prev = scan_history[-1]
    oldest_available = scan_history[-min(len(scan_history), 5)]
    prev_top50 = {(m["token"], m.get("dex", "")) for m in scan_history[-1:]}

    recent_contribs: list[float] = []
    for snap in scan_history[-5:]:
        recent_contribs.append(safe_float(snap.get("contribution", 0)))
    recent_contribs.append(safe_float(market["contribution"]))

    scored = score_market(
        market,
        latest_prev,
        oldest_available,
        prev_top50,
        recent_contribs,
        hour_utc,
        inputs,
    )
    if scored is None:
        return None

    score, reasons, meta = scored
    vol_ratio, vol_strong = volume_ratio(volumes_1h)
    if not vol_strong:
        return None
    if vol_ratio >= min_vol_ratio:
        reasons = list(reasons) + [f"VOL_CONFIRMED {vol_ratio:.1f}x"]

    direction = market["direction"]
    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "vol_ratio": round(vol_ratio, 2),
        "leverage": float(inputs.get("leverage", DEFAULT_LEVERAGE)),
        "margin_pct": float(inputs.get("margin_pct", inputs.get("marginPct", MARGIN_PCT))),
        **meta,
    }
