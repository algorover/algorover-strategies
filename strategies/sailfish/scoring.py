"""Sailfish relative-strength thesis math ported verbatim from Senpi scoring.py."""

from __future__ import annotations


def relative_strength(closes: list[float], lookback: int) -> float | None:
    """Percent change of the latest close vs the close `lookback` bars ago."""
    if not closes or len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref is None or ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def rank_assets(strength_by_asset: dict[str, float | None]) -> list[tuple[str, float]]:
    """Sort assets by strength descending; drop None values."""
    pairs = [(asset, strength) for asset, strength in strength_by_asset.items() if strength is not None]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs


def leader_above_runner_up(
    ranked: list[tuple[str, float]],
    min_leader_rs_pct: float,
    margin_pct: float,
) -> tuple[str, float, float] | None:
    """Return leader iff RS floor and margin-vs-runner-up gates pass."""
    if not ranked:
        return None
    leader_asset, leader_rs = ranked[0]
    if leader_rs < min_leader_rs_pct:
        return None
    if len(ranked) == 1:
        return leader_asset, leader_rs, float("inf")
    runner_rs = ranked[1][1]
    margin = leader_rs - runner_rs
    if margin < margin_pct:
        return None
    return leader_asset, leader_rs, margin


def build_score(
    leader_asset: str,
    leader_rs: float,
    margin_vs_runner: float,
    has_held: bool,
) -> tuple[float, list[str]]:
    """Port of Senpi main() inline scoring. Max score ~5."""
    score = 3.0
    margin_finite = margin_vs_runner if margin_vs_runner != float("inf") else 0.0
    reasons = [
        f"{leader_asset}_rs_{leader_rs:+.2f}%",
        f"margin_vs_runner_up_{margin_finite:+.2f}pp",
    ]
    if leader_rs >= 4.0:
        score += 1.0
        reasons.append("leader_strong")
    if margin_vs_runner >= 3.0:
        score += 1.0
        reasons.append("dominant_margin")
    if has_held:
        reasons.append("post_dsl_re_entry")
    return score, reasons


def build_signal(
    strength_by_asset: dict[str, float | None],
    inputs: dict[str, float | int | bool],
) -> dict[str, object] | None:
    """Pure scan logic: rank universe and return ETH long thesis when gates pass."""
    lookback = int(inputs.get("rs_lookback_bars", inputs.get("rsLookbackBars", 16)))
    min_leader_rs = float(inputs.get("min_leader_rs_pct", inputs.get("minLeaderRsPct", 1.0)))
    leader_margin = float(inputs.get("leader_margin_pct", inputs.get("leaderMarginPct", 1.5)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", 4)))
    trade_asset = str(inputs.get("trade_asset", "ETH")).upper()
    has_held = bool(inputs.get("has_held", False))

    ranked = rank_assets(strength_by_asset)
    picked = leader_above_runner_up(ranked, min_leader_rs, leader_margin)
    if picked is None:
        return None

    leader_asset, leader_rs, margin_vs_runner = picked
    if leader_asset != trade_asset:
        return None

    score, reasons = build_score(leader_asset, leader_rs, margin_vs_runner, has_held)
    if score < min_score:
        return None

    return {
        "direction": "LONG",
        "score": score,
        "reasons": reasons,
        "leader_rs_pct": leader_rs,
        "leader_margin_pct": margin_vs_runner if margin_vs_runner != float("inf") else 0.0,
        "rank_snapshot": [{"asset": asset, "rs": round(rs, 2)} for asset, rs in ranked[:6]],
    }
