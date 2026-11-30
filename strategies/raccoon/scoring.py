"""Raccoon thesis math ported from Senpi — weekend window + 48h move, 4h/1d replaces SM."""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
from typing import Any

WEEKEND_START_DOW = 4  # Friday
WEEKEND_START_HOUR = 22
WEEKEND_END_DOW = 0  # Monday
WEEKEND_END_HOUR = 0

DEFAULT_MIN_SCORE = 5.0
DEFAULT_MIN_MOVE_PCT = 2.0
DEFAULT_STRONG_STRUCTURE = 0.8


def in_weekend_window(now: datetime) -> bool:
    """True iff `now` (UTC) falls in Fri 22:00 UTC -> Mon 00:00 UTC."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    dow = now.weekday()
    hour = now.hour
    if dow == WEEKEND_START_DOW and hour >= WEEKEND_START_HOUR:
        return True
    if dow in (5, 6):
        return True
    if dow == WEEKEND_END_DOW and hour < WEEKEND_END_HOUR:
        return True
    return False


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


def detect_directional_move(
    closes: list[float],
    volumes: list[float],
    min_pct: float = DEFAULT_MIN_MOVE_PCT,
) -> tuple[str | None, float, float]:
    """48h move on 1h bars with recent-vs-prior volume ratio. Ported from Senpi raccoon."""
    if len(closes) < 24:
        return None, 0.0, 1.0

    earlier = closes[-48] if len(closes) >= 48 else closes[0]
    latest = closes[-1]
    if earlier <= 0 or latest <= 0:
        return None, 0.0, 1.0

    move_pct = ((latest - earlier) / earlier) * 100.0
    abs_move = abs(move_pct)
    if abs_move < min_pct:
        return None, 0.0, 1.0

    if len(volumes) >= 24:
        recent_vol = sum(volumes[-6:]) / 6.0
        prior_vol = sum(volumes[-24:-6]) / 18.0
        vol_x = recent_vol / prior_vol if prior_vol > 0 else 1.0
    else:
        vol_x = 1.0

    direction = "LONG" if move_pct > 0 else "SHORT"
    return direction, abs_move, vol_x


def build_thesis(
    closes_1h: list[float],
    volumes_1h: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    now: datetime,
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Weekend reconciliation thesis: 48h move + volume, 4h/1d trend replaces SM gate."""
    inputs = inputs or {}
    lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    min_score = float(inputs.get("min_score", inputs.get("minScore", DEFAULT_MIN_SCORE)))
    min_move = float(inputs.get("min_move_abs_pct", inputs.get("minMoveAbsPct", DEFAULT_MIN_MOVE_PCT)))
    strong_structure = float(
        inputs.get("strong_structure", inputs.get("strongStructure", DEFAULT_STRONG_STRUCTURE))
    )

    if not in_weekend_window(now):
        return None

    direction, move_pct, vol_x = detect_directional_move(closes_1h, volumes_1h, min_move)
    if direction is None:
        return None

    if len(lows_4h) < lookback or len(highs_4h) < lookback:
        return None
    if len(lows_1d) < lookback or len(highs_1d) < lookback:
        return None

    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, lookback)
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, lookback)
    if trend_4h == "NEUTRAL" or trend_1d == "NEUTRAL":
        return None
    if (direction == "LONG" and trend_4h != "BULLISH") or (direction == "SHORT" and trend_4h != "BEARISH"):
        return None
    if (direction == "LONG" and trend_1d != "BULLISH") or (direction == "SHORT" and trend_1d != "BEARISH"):
        return None

    score = 0.0
    reasons: list[str] = []
    if move_pct >= 4.0:
        score += 3.0
        reasons.append(f"move_strong_{move_pct:+.2f}%")
    elif move_pct >= 2.5:
        score += 2.0
        reasons.append(f"move_{move_pct:+.2f}%")
    else:
        score += 1.0
        reasons.append(f"move_weak_{move_pct:+.2f}%")

    score += 2.0
    reasons.append(f"trend_aligned_4h_{strength_4h:.0%}_1d_{strength_1d:.0%}")

    if strength_4h >= strong_structure or strength_1d >= strong_structure:
        score += 1.0
        reasons.append("trend_strong_structure")

    if vol_x >= 1.5:
        score += 1.0
        reasons.append(f"vol_{vol_x:.1f}x")

    if score < min_score:
        return None

    signed_move = move_pct if direction == "LONG" else -move_pct
    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "move_pct": round(signed_move, 3),
        "vol_ratio": round(vol_x, 2),
        "trend_4h": trend_4h,
        "trend_1d": trend_1d,
        "weekend_window": True,
    }
