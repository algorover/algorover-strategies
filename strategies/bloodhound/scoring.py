"""Bloodhound thesis math ported from Senpi — chart-pattern recognition."""

from __future__ import annotations

from typing import Any


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _close(candle: dict[str, float]) -> float:
    return _f(candle.get("c", candle.get("close", 0)))


def _high(candle: dict[str, float]) -> float:
    return _f(candle.get("h", candle.get("high", 0)))


def _low(candle: dict[str, float]) -> float:
    return _f(candle.get("l", candle.get("low", 0)))


def _vol(candle: dict[str, float]) -> float:
    return _f(candle.get("v", candle.get("volume", 0)))


def _push(pivots: list[tuple[int, float]], idx: int, price: float, k: int, *, keep_max: bool) -> None:
    if pivots and idx - pivots[-1][0] <= k:
        if (keep_max and price >= pivots[-1][1]) or (not keep_max and price <= pivots[-1][1]):
            pivots[-1] = (idx, price)
        return
    pivots.append((idx, price))


def swing_points(
    candles: list[dict[str, float]], k: int = 2
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    highs: list[tuple[int, float]] = []
    lows: list[tuple[int, float]] = []
    n = len(candles)
    if n < 2 * k + 1 or k < 1:
        return highs, lows
    for i in range(k, n - k):
        high = _high(candles[i])
        low = _low(candles[i])
        window = range(i - k, i + k + 1)
        if all(high >= _high(candles[j]) for j in window) and any(
            high > _high(candles[j]) for j in window if j != i
        ):
            _push(highs, i, high, k, keep_max=True)
        if all(low <= _low(candles[j]) for j in window) and any(
            low < _low(candles[j]) for j in window if j != i
        ):
            _push(lows, i, low, k, keep_max=False)
    return highs, lows


def _pct_apart(a: float, b: float) -> float:
    mean = (abs(a) + abs(b)) / 2.0
    return 0.0 if mean <= 0 else abs(a - b) / mean * 100.0


def double_bottom(
    candles: list[dict[str, float]],
    highs: list[tuple[int, float]],
    lows: list[tuple[int, float]],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    tol = float(inputs.get("levelTolerancePct", inputs.get("level_tolerance_pct", 1.8)))
    min_sep = int(inputs.get("minPivotSeparation", inputs.get("min_pivot_separation", 4)))
    max_age = int(inputs.get("maxPatternAgeBars", inputs.get("max_pattern_age_bars", 14)))

    if len(lows) < 2 or not highs:
        return None
    (i1, l1), (i2, l2) = lows[-2], lows[-1]
    if i2 - i1 < min_sep:
        return None
    if _pct_apart(l1, l2) > tol:
        return None
    necks = [(i, h) for i, h in highs if i1 < i < i2]
    if not necks:
        return None
    ni, neck = max(necks, key=lambda t: t[1])
    if len(candles) - 1 - i2 > max_age:
        return None
    last = _close(candles[-1])
    depth_pct = (neck - min(l1, l2)) / neck * 100.0 if neck > 0 else 0.0
    if depth_pct < float(inputs.get("minPatternDepthPct", inputs.get("min_pattern_depth_pct", 2.0))):
        return None
    return {
        "pattern": "double_bottom",
        "direction": "LONG",
        "neckline": neck,
        "confirmed": last > neck,
        "depth_pct": depth_pct,
        "levels": [l1, l2],
        "neck_idx": ni,
        "second_idx": i2,
    }


def double_top(
    candles: list[dict[str, float]],
    highs: list[tuple[int, float]],
    lows: list[tuple[int, float]],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    tol = float(inputs.get("levelTolerancePct", inputs.get("level_tolerance_pct", 1.8)))
    min_sep = int(inputs.get("minPivotSeparation", inputs.get("min_pivot_separation", 4)))
    max_age = int(inputs.get("maxPatternAgeBars", inputs.get("max_pattern_age_bars", 14)))

    if len(highs) < 2 or not lows:
        return None
    (i1, h1), (i2, h2) = highs[-2], highs[-1]
    if i2 - i1 < min_sep:
        return None
    if _pct_apart(h1, h2) > tol:
        return None
    troughs = [(i, l) for i, l in lows if i1 < i < i2]
    if not troughs:
        return None
    ni, neck = min(troughs, key=lambda t: t[1])
    if len(candles) - 1 - i2 > max_age:
        return None
    last = _close(candles[-1])
    depth_pct = (max(h1, h2) - neck) / neck * 100.0 if neck > 0 else 0.0
    if depth_pct < float(inputs.get("minPatternDepthPct", inputs.get("min_pattern_depth_pct", 2.0))):
        return None
    return {
        "pattern": "double_top",
        "direction": "SHORT",
        "neckline": neck,
        "confirmed": last < neck,
        "depth_pct": depth_pct,
        "levels": [h1, h2],
        "neck_idx": ni,
        "second_idx": i2,
    }


def structure_trend(
    highs: list[tuple[int, float]],
    lows: list[tuple[int, float]],
    min_move_pct: float = 1.5,
) -> dict[str, Any] | None:
    if len(highs) < 2 or len(lows) < 2:
        return None
    h_step = _pct_apart(highs[-1][1], highs[-2][1])
    l_step = _pct_apart(lows[-1][1], lows[-2][1])
    if h_step < min_move_pct or l_step < min_move_pct:
        return None
    hh = highs[-1][1] > highs[-2][1]
    hl = lows[-1][1] > lows[-2][1]
    ll = lows[-1][1] < lows[-2][1]
    lh = highs[-1][1] < highs[-2][1]
    depth = min(h_step, l_step)
    if hh and hl:
        return {
            "pattern": "higher_high",
            "direction": "LONG",
            "confirmed": True,
            "neckline": highs[-2][1],
            "depth_pct": depth,
            "levels": [],
            "second_idx": highs[-1][0],
        }
    if ll and lh:
        return {
            "pattern": "lower_low",
            "direction": "SHORT",
            "confirmed": True,
            "neckline": lows[-2][1],
            "depth_pct": depth,
            "levels": [],
            "second_idx": lows[-1][0],
        }
    return None


def volume_confirms(candles: list[dict[str, float]], pattern_idx: int | None, bars: int = 3, baseline: int = 12) -> float:
    if pattern_idx is None or len(candles) < baseline + bars:
        return 0.0
    recent = [_vol(c) for c in candles[-bars:]]
    base = [_vol(c) for c in candles[-(baseline + bars) : -bars]]
    base_mean = sum(base) / len(base) if base else 0.0
    if base_mean <= 0:
        return 0.0
    return (sum(recent) / len(recent)) / base_mean


def trend_structure_4h(candles: list[dict[str, float]], bars: int = 6) -> str:
    if len(candles) < bars:
        return "NEUTRAL"
    highs = [_high(c) for c in candles[-bars:]]
    lows = [_low(c) for c in candles[-bars:]]
    up = sum(1 for i in range(1, len(highs)) if highs[i] > highs[i - 1])
    down = sum(1 for i in range(1, len(lows)) if lows[i] < lows[i - 1])
    n = len(highs) - 1
    if up >= n * 0.6:
        return "UP"
    if down >= n * 0.6:
        return "DOWN"
    return "NEUTRAL"


def build_thesis(
    coin: str,
    candles: list[dict[str, float]],
    candles_4h: list[dict[str, float]],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    k = int(inputs.get("pivotWindow", inputs.get("pivot_window", 2)))
    min_vol_ratio = float(inputs.get("minVolumeRatio", inputs.get("min_volume_ratio", 1.15)))
    require_confirmed = bool(inputs.get("requireConfirmed", inputs.get("require_confirmed", True)))
    good_depth = float(inputs.get("goodDepthPct", inputs.get("good_depth_pct", 4.0)))

    if len(candles) < int(inputs.get("minCandles", inputs.get("min_candles", 40))):
        return None
    highs, lows = swing_points(candles, k)

    found = [
        p
        for p in (
            double_bottom(candles, highs, lows, inputs),
            double_top(candles, highs, lows, inputs),
        )
        if p
    ]
    if not found:
        structure = structure_trend(
            highs,
            lows,
            float(inputs.get("minStructureMovePct", inputs.get("min_structure_move_pct", 1.5))),
        )
        if structure:
            found = [structure]
    if not found:
        return None

    found.sort(key=lambda p: (p["confirmed"], p["depth_pct"]), reverse=True)
    pat = found[0]
    if require_confirmed and not pat["confirmed"]:
        return None

    is_reversal = pat["pattern"] in ("double_bottom", "double_top")
    score = 5 if (is_reversal and pat["confirmed"]) else 3
    reasons = [
        f"{pat['pattern'].replace('_', ' ')} "
        f"{'confirmed (neckline broken)' if pat['confirmed'] else 'forming'}"
    ]

    vol_ratio = volume_confirms(candles, pat.get("second_idx"))
    if vol_ratio >= min_vol_ratio:
        score += 2
        reasons.append(f"volume {vol_ratio:.2f}x baseline on the pattern")
    else:
        reasons.append(f"volume only {vol_ratio:.2f}x baseline")

    if pat["depth_pct"] >= good_depth:
        score += 2
        reasons.append(f"pattern depth {pat['depth_pct']:.1f}%")
    elif is_reversal:
        reasons.append(f"shallow pattern ({pat['depth_pct']:.1f}%)")

    trend_4h = trend_structure_4h(candles_4h)
    if (trend_4h == "UP" and pat["direction"] == "LONG") or (
        trend_4h == "DOWN" and pat["direction"] == "SHORT"
    ):
        score += 1
        reasons.append(f"4h trend {trend_4h} agrees")
    elif trend_4h != "NEUTRAL":
        score -= 1
        reasons.append(f"4h trend {trend_4h} opposes")

    return {
        "coin": coin,
        "direction": pat["direction"],
        "score": max(0, score),
        "pattern": pat["pattern"],
        "confirmed": pat["confirmed"],
        "depth_pct": round(pat["depth_pct"], 3),
        "neckline": round(pat["neckline"], 8),
        "vol_ratio": round(vol_ratio, 3),
        "trend_4h": trend_4h,
        "reasons": reasons,
    }


def margin_tier_pct(score: float, base_pct: float) -> float:
    if score >= 8:
        return base_pct * 1.5
    if score >= 6:
        return base_pct * 1.25
    return base_pct
