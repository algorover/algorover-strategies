"""Manta thesis math ported from Senpi — top-down multi-timeframe structure."""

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


def _push(pivots: list[tuple[int, float]], idx: int, price: float, k: int, *, keep_max: bool) -> None:
    if pivots and idx - pivots[-1][0] <= k:
        if (keep_max and price >= pivots[-1][1]) or (not keep_max and price <= pivots[-1][1]):
            pivots[-1] = (idx, price)
        return
    pivots.append((idx, price))


def swing_points(candles: list[dict[str, float]], k: int = 2) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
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


def timeframe_bias(candles: list[dict[str, float]], k: int = 2, min_step_pct: float = 0.15) -> str:
    highs, lows = swing_points(candles, k)
    if len(highs) < 2 or len(lows) < 2:
        return "NEUTRAL"
    hh = highs[-1][1] > highs[-2][1]
    hl = lows[-1][1] > lows[-2][1]
    ll = lows[-1][1] < lows[-2][1]
    lh = highs[-1][1] < highs[-2][1]
    ref = abs(highs[-2][1]) or 1.0
    h_step = abs(highs[-1][1] - highs[-2][1]) / ref * 100.0
    l_step = abs(lows[-1][1] - lows[-2][1]) / (abs(lows[-2][1]) or 1.0) * 100.0
    if max(h_step, l_step) < min_step_pct:
        return "NEUTRAL"
    if hh and hl:
        return "UP"
    if ll and lh:
        return "DOWN"
    return "NEUTRAL"


def aligned_bias(
    daily: list[dict[str, float]],
    h4: list[dict[str, float]],
    h1: list[dict[str, float]],
    inputs: dict[str, Any],
) -> tuple[str | None, tuple[str, str, str]]:
    k = int(inputs.get("pivotWindow", inputs.get("pivot_window", 2)))
    step = float(inputs.get("minStructureStepPct", inputs.get("min_structure_step_pct", 0.15)))
    require_all = bool(inputs.get("requireAllThree", inputs.get("require_all_three", True)))

    bd = timeframe_bias(daily, k, step)
    b4 = timeframe_bias(h4, k, step)
    b1 = timeframe_bias(h1, k, step)
    if bd == "NEUTRAL" or bd != b4:
        return None, (bd, b4, b1)
    if require_all:
        if b1 != bd:
            return None, (bd, b4, b1)
    elif b1 not in (bd, "NEUTRAL"):
        return None, (bd, b4, b1)
    return bd, (bd, b4, b1)


def find_aoi(
    candles_4h: list[dict[str, float]],
    bias: str,
    inputs: dict[str, Any],
) -> tuple[float, float] | None:
    k = int(inputs.get("pivotWindow", inputs.get("pivot_window", 2)))
    pad = float(inputs.get("aoiPaddingPct", inputs.get("aoi_padding_pct", 0.12))) / 100.0
    max_age = int(inputs.get("maxAoiAgeBars", inputs.get("max_aoi_age_bars", 30)))

    highs, lows = swing_points(candles_4h, k)
    n = len(candles_4h)
    if bias == "UP":
        if not lows:
            return None
        idx, level = lows[-1]
    else:
        if not highs:
            return None
        idx, level = highs[-1]
    if n - 1 - idx > max_age or level <= 0:
        return None
    return level * (1 - pad), level * (1 + pad)


def touched_aoi(
    candles_15m: list[dict[str, float]],
    aoi: tuple[float, float],
    bars: int,
) -> tuple[bool, int | None]:
    if not candles_15m:
        return False, None
    lo, hi = aoi
    window = candles_15m[-int(max(1, bars)) :]
    for offset, candle in enumerate(reversed(window)):
        if _low(candle) <= hi and _high(candle) >= lo:
            return True, offset
    return False, None


def structure_break(
    candles_15m: list[dict[str, float]],
    bias: str,
    inputs: dict[str, Any],
) -> tuple[bool, float | None, str | None]:
    k = int(inputs.get("pivotWindow15m", inputs.get("pivot_window_15m", 1)))
    lookback = int(inputs.get("triggerLookbackBars", inputs.get("trigger_lookback_bars", 12)))
    if len(candles_15m) < lookback + 2 * k + 1:
        return False, None, None
    recent = candles_15m[-(lookback + 2 * k + 1) :]
    highs, lows = swing_points(recent, k)
    last = _close(recent[-1])
    if bias == "UP":
        if not highs:
            return False, None, None
        level = highs[-1][1]
        return last > level, level, "continuation"
    if not lows:
        return False, None, None
    level = lows[-1][1]
    return last < level, level, "continuation"


def displacement_pct(candles_15m: list[dict[str, float]], bars: int = 3) -> float:
    if len(candles_15m) < bars + 1:
        return 0.0
    start = _close(candles_15m[-(bars + 1)])
    end = _close(candles_15m[-1])
    return 0.0 if start <= 0 else abs(end - start) / start * 100.0


def build_thesis(
    coin: str,
    daily: list[dict[str, float]],
    h4: list[dict[str, float]],
    h1: list[dict[str, float]],
    m15: list[dict[str, float]],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    min_disp = float(inputs.get("minDisplacementPct", inputs.get("min_displacement_pct", 0.08)))
    min_candles = int(inputs.get("minCandles", inputs.get("min_candles", 20)))

    if min(len(daily), len(h4), len(h1), len(m15)) < min_candles:
        return None

    bias, seen = aligned_bias(daily, h4, h1, inputs)
    if bias is None:
        return None
    direction = "LONG" if bias == "UP" else "SHORT"
    reasons = [f"D/4h/1h all {bias} ({'/'.join(seen)})"]

    aoi = find_aoi(h4, bias, inputs)
    if aoi is None:
        return None
    touched, bars_ago = touched_aoi(
        m15,
        aoi,
        int(inputs.get("aoiTouchWindowBars", inputs.get("aoi_touch_window_bars", 8))),
    )
    if not touched:
        return None
    reasons.append(
        f"price tagged the 4h AOI [{aoi[0]:.6g}, {aoi[1]:.6g}] "
        f"{'this bar' if bars_ago == 0 else f'{bars_ago} bars ago'}"
    )

    broke, level, kind = structure_break(m15, bias, inputs)
    if not broke or level is None or kind is None:
        return None
    reasons.append(f"15m {kind} break of {level:.6g}")

    score = 4 + 3 + 2
    disp = displacement_pct(m15)
    if disp >= min_disp:
        score += 1
        reasons.append(f"displacement {disp:.3f}% confirms the break")
    else:
        reasons.append(f"weak displacement {disp:.3f}%")

    return {
        "coin": coin,
        "direction": direction,
        "score": score,
        "bias": bias,
        "biases": list(seen),
        "aoi_low": aoi[0],
        "aoi_high": aoi[1],
        "trigger_level": level,
        "displacement_pct": round(disp, 4),
        "reasons": reasons,
    }


def margin_tier_pct(score: float, base_pct: float) -> float:
    if score >= 9:
        return base_pct * 1.5
    if score >= 8:
        return base_pct * 1.25
    return base_pct
