"""Osprey cross-venue lag math ported verbatim from Senpi (pure functions, no I/O).

When a crypto leader (BTC) makes a strong move, the proxy (ETH) may lag behind.
Each evaluation measures:

    expected_move = leader_move_pct * proxy_beta
    gap = expected_move - proxy_actual_move

A gap sharing the leader's sign means the proxy still owes catch-up.
"""

from __future__ import annotations


def _f(v, d=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def move_pct(closes: list[float], lookback: int) -> float | None:
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def catchup_gap(leader_move: float, proxy_move: float, beta: float) -> float:
    return (leader_move * beta) - proxy_move


def lag_direction(
    leader_move: float | None,
    gap: float | None,
    min_leader_move: float,
    min_gap: float,
) -> str | None:
    if leader_move is None or gap is None:
        return None
    if abs(leader_move) < min_leader_move:
        return None
    if abs(gap) < min_gap:
        return None
    if (leader_move > 0) != (gap > 0):
        return None
    return "LONG" if gap > 0 else "SHORT"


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
    return ((recent - earlier) / earlier) * 100


def build_thesis(
    leader_move: float,
    proxy_closes: list[float],
    proxy_volumes: list[float],
    inputs: dict,
    sm: tuple[str | None, float] | None = None,
) -> dict | None:
    """Build a scored thesis for the ETH proxy leg. SM is omitted in Tier B."""
    beta = float(inputs.get("proxy_beta", inputs.get("proxyBeta", 1.0)))
    lookback = int(inputs.get("move_lookback_bars", inputs.get("moveLookbackBars", 4)))
    min_leader = float(inputs.get("min_leader_move_pct", inputs.get("minLeaderMovePct", 2.0)))
    min_gap = float(inputs.get("min_gap_pct", inputs.get("minGapPct", 2.0)))
    strong_gap = float(inputs.get("strong_gap_pct", inputs.get("strongGapPct", 5.0)))
    sm_min = float(inputs.get("sm_tilt_min_pct", inputs.get("smTiltMinPct", 55)))
    sm_strong = float(inputs.get("sm_strong_tilt_pct", inputs.get("smStrongTiltPct", 70)))

    proxy_move = move_pct(proxy_closes, lookback)
    if proxy_move is None:
        return None
    gap = catchup_gap(leader_move, proxy_move, beta)
    direction = lag_direction(leader_move, gap, min_leader, min_gap)
    if direction is None:
        return None

    sm_dir, sm_tilt = sm if sm else (None, 0.0)
    vol_trend = volume_trend(proxy_volumes)

    score = 0
    reasons = [
        f"leader_{leader_move:+.1f}%",
        f"proxy_lag_{proxy_move:+.1f}%",
        f"gap_{gap:+.1f}%",
    ]
    score += 2
    if abs(gap) >= strong_gap:
        score += 2
        reasons.append(f"gap_strong_{gap:+.1f}%")
    if sm_dir == direction and sm_tilt >= sm_min:
        score += 1
        reasons.append(f"sm_confirms_{sm_tilt:.0f}%")
    if sm_tilt >= sm_strong:
        score += 1
        reasons.append("sm_strong")
    if vol_trend > 15:
        score += 1
        reasons.append(f"vol_rising_{vol_trend:+.0f}%")

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "leader_move_pct": round(leader_move, 2),
        "proxy_move_pct": round(proxy_move, 2),
        "gap_pct": round(gap, 2),
        "beta": beta,
        "volume_trend_pct": round(vol_trend, 2),
    }
