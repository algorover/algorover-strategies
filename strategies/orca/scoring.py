"""Orca thesis math ported from Senpi — rank-jump striker on single-instrument momentum."""

from __future__ import annotations

from typing import Any


STRIKER_MIN_SCORE = 9
STRIKER_MIN_REASONS = 4
STRIKER_MIN_RANK_JUMP = 15
STRIKER_MIN_PREV_RANK = 25
STRIKER_MIN_VOL_RATIO = 1.5
DEFAULT_LEVERAGE = 7
MARGIN_PCT = 18.0


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def check_4h_alignment(direction: str, price_chg_4h: float) -> bool:
    if direction == "LONG" and price_chg_4h > 0:
        return True
    if direction == "SHORT" and price_chg_4h < 0:
        return True
    return False


def time_of_day_modifier(hour_utc: int) -> tuple[int, str | None]:
    if 13 <= hour_utc <= 21:
        return 1, "US_SESSION"
    return 0, None


def synthetic_momentum_rank(p1h: float, p4h: float, direction: str) -> int:
    """Map aligned momentum to a 1-50 rank (1 = strongest burst)."""
    if direction == "LONG":
        score = p1h + 0.3 * p4h
    else:
        score = -p1h - 0.3 * p4h
    return int(max(1, min(50, round(25.0 - score * 7.0))))


def momentum_rank(hourly_returns: list[float]) -> int | None:
    """Rank latest hourly return among the window (1 = strongest momentum)."""
    if len(hourly_returns) < 2:
        return None
    latest = hourly_returns[-1]
    window = hourly_returns[:-1]
    if not window:
        return None
    stronger = sum(1 for value in window if value > latest)
    return stronger + 1


def pct_move(closes: list[float], lookback: int) -> float | None:
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def volume_ratio(volumes: list[float], lookback: int = 24) -> tuple[float, bool]:
    """Recent-hour volume vs the prior baseline window."""
    if len(volumes) < 8:
        return 0.0, True
    window = volumes[-lookback:] if len(volumes) >= lookback else list(volumes)
    recent_n = min(4, max(1, len(window) // 4))
    recent = sum(window[-recent_n:]) / recent_n
    baseline_slice = window[:-recent_n]
    if not baseline_slice:
        return 0.0, True
    baseline = sum(baseline_slice) / len(baseline_slice)
    if baseline <= 0:
        return 0.0, True
    ratio = recent / baseline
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
    """Score a single normalized market for Orca FIRST_JUMP / IMMEDIATE_MOVER."""
    inputs = inputs or {}
    min_score = float(inputs.get("min_score", inputs.get("minScore", STRIKER_MIN_SCORE)))
    min_reasons = int(inputs.get("min_reasons", inputs.get("minReasons", STRIKER_MIN_REASONS)))
    min_rank_jump = int(inputs.get("min_rank_jump", inputs.get("minRankJump", STRIKER_MIN_RANK_JUMP)))
    min_prev_rank = int(inputs.get("min_prev_rank", inputs.get("minPrevRank", STRIKER_MIN_PREV_RANK)))
    top_rank_cutoff = int(inputs.get("top_rank_cutoff", inputs.get("topRankCutoff", 10)))

    token = market["token"]
    dex = market.get("dex", "")
    current_rank = int(market["rank"])
    direction = market["direction"]
    current_contrib = safe_float(market["contribution"])

    if not check_4h_alignment(direction, safe_float(market.get("price_chg_4h", 0))):
        return None
    if latest_prev is None:
        return None

    prev_market = latest_prev
    # Single-asset port: skip when the prior scan was already a top leader (Senpi crowded-top gate).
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
    if rank_jump < min_rank_jump:
        return None

    contrib_velocity = 0.0
    if len(recent_contribs) >= 2:
        deltas = [recent_contribs[i + 1] - recent_contribs[i] for i in range(len(recent_contribs) - 1)]
        contrib_velocity = sum(deltas) / len(deltas) * 100.0

    score = 0.0
    if is_first_jump:
        score += 3.0
    if is_immediate:
        score += 2.0
    if is_contrib_explosion:
        score += 2.0
    if abs(contrib_velocity) > 10:
        score += 2.0
        reasons.append(f"HIGH_VELOCITY {abs(contrib_velocity):.1f}")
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

    meta = {
        "mode": "STRIKER",
        "currentRank": current_rank,
        "rankJump": rank_jump,
        "isFirstJump": is_first_jump,
        "isImmediate": is_immediate,
        "isContribExplosion": is_contrib_explosion,
        "contribVelocity": round(contrib_velocity, 4),
        "contribution": round(current_contrib * 100, 3),
        "traders": int(market.get("traders", 0)),
        "priceChg4h": safe_float(market.get("price_chg_4h", 0)),
    }
    return score, reasons, meta


def build_market_snapshot(
    token: str,
    hourly_returns: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
    closes_15m: list[float],
    rank_window: int,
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
    hourly_returns: list[float],
    closes_1h: list[float],
    closes_4h: list[float],
    closes_15m: list[float],
    volumes_1h: list[float],
    scan_history: list[dict[str, Any]],
    hour_utc: int,
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Evaluate Orca striker thesis on single ETH using momentum rank history."""
    token = str(inputs.get("token", "ETH"))
    rank_window = int(inputs.get("rank_window", inputs.get("rankWindow", 48)))
    min_vol_ratio = float(inputs.get("min_vol_ratio", inputs.get("minVolRatio", STRIKER_MIN_VOL_RATIO)))

    market = build_market_snapshot(token, hourly_returns, closes_1h, closes_4h, closes_15m, rank_window)
    if market is None:
        return None
    c15m = safe_float(market.get("cc_15m", 0))
    direction = market["direction"]
    if direction == "LONG" and c15m <= 0:
        return None
    if direction == "SHORT" and c15m >= 0:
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
    if not vol_strong and vol_ratio > 0:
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
