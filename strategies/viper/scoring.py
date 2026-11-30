"""Viper SMC/ICT structure math ported from Senpi — pure OHLC, no I/O."""

from __future__ import annotations

from typing import Any


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _close(candle: dict[str, float]) -> float:
    return _f(candle.get("close", candle.get("c", 0)))


def _high(candle: dict[str, float]) -> float:
    return _f(candle.get("high", candle.get("h", 0)))


def _low(candle: dict[str, float]) -> float:
    return _f(candle.get("low", candle.get("l", 0)))


def swings(candles: list[dict[str, float]], left: int = 2, right: int = 2) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    n = len(candles)
    left = max(1, int(left))
    right = max(1, int(right))
    if n < left + right + 1:
        return out
    for index in range(left, n - right):
        hi = _high(candles[index])
        lo = _low(candles[index])
        is_high = all(hi > _high(candles[j]) for j in range(index - left, index)) and all(
            hi > _high(candles[j]) for j in range(index + 1, index + right + 1)
        )
        is_low = all(lo < _low(candles[j]) for j in range(index - left, index)) and all(
            lo < _low(candles[j]) for j in range(index + 1, index + right + 1)
        )
        if is_high:
            out.append({"idx": index, "price": hi, "kind": "high"})
        if is_low:
            out.append({"idx": index, "price": lo, "kind": "low"})
    return out


def _highs(pivots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [pivot for pivot in pivots if pivot["kind"] == "high"]


def _lows(pivots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [pivot for pivot in pivots if pivot["kind"] == "low"]


def _bias(highs: list[dict[str, Any]], lows: list[dict[str, Any]]) -> str:
    if len(highs) >= 2 and len(lows) >= 2:
        hh = highs[-1]["price"] > highs[-2]["price"]
        lh = highs[-1]["price"] < highs[-2]["price"]
        hl = lows[-1]["price"] > lows[-2]["price"]
        ll = lows[-1]["price"] < lows[-2]["price"]
        if hh and hl:
            return "BULLISH"
        if lh and ll:
            return "BEARISH"
    return "NEUTRAL"


def structure(candles: list[dict[str, float]], left: int = 2, right: int = 2) -> tuple[str | None, str]:
    piv = swings(candles, left, right)
    highs, lows = _highs(piv), _lows(piv)
    if not candles or not highs or not lows:
        return None, "NONE"
    swing_high = highs[-1]["price"]
    swing_low = lows[-1]["price"]
    close = _close(candles[-1])
    bias = _bias(highs, lows)
    if close > swing_high:
        return ("LONG", "CHoCH" if bias == "BEARISH" else "BOS")
    if close < swing_low:
        return ("SHORT", "CHoCH" if bias == "BULLISH" else "BOS")
    return None, "NONE"


def liquidity_sweep(candles: list[dict[str, float]], left: int = 2, right: int = 2) -> tuple[bool, str | None]:
    if not candles:
        return False, None
    piv = swings(candles, left, right)
    highs, lows = _highs(piv), _lows(piv)
    last = candles[-1]
    high = _high(last)
    low = _low(last)
    close = _close(last)
    if highs:
        swing_high = highs[-1]["price"]
        if high > swing_high and close < swing_high:
            return True, "SHORT"
    if lows:
        swing_low = lows[-1]["price"]
        if low < swing_low and close > swing_low:
            return True, "LONG"
    return False, None


def fvg(candles: list[dict[str, float]], lookback: int = 5) -> tuple[bool, str | None]:
    n = len(candles)
    if n < 3:
        return False, None
    lo_i = max(1, n - 1 - int(max(1, lookback)))
    for index in range(n - 2, lo_i - 1, -1):
        if index < 1 or index + 1 > n - 1:
            continue
        if _high(candles[index - 1]) < _low(candles[index + 1]):
            return True, "LONG"
        if _low(candles[index - 1]) > _high(candles[index + 1]):
            return True, "SHORT"
    return False, None


def score_structure(
    candles_1h: list[dict[str, float]],
    candles_4h: list[dict[str, float]],
    inputs: dict[str, Any] | None,
) -> dict[str, Any] | None:
    inputs = inputs or {}
    left = int(_f(inputs.get("swing_left", inputs.get("swingLeft")), 2))
    right = int(_f(inputs.get("swing_right", inputs.get("swingRight")), 2))

    direction, kind = structure(candles_1h, left, right)
    if direction is None:
        return None

    reasons: list[str] = []
    score = 3.0 if kind == "BOS" else 2.0
    reasons.append(f"1h_{kind.lower()}_{direction.lower()}")

    swept, sweep_dir = liquidity_sweep(candles_1h, left, right)
    if swept and sweep_dir == direction:
        score += 2.0
        reasons.append(f"sweep_aligned_{sweep_dir.lower()}")
    elif swept and sweep_dir is not None:
        reasons.append(f"sweep_opposing_{sweep_dir.lower()}")

    present, fvg_dir = fvg(candles_1h)
    if present and fvg_dir == direction:
        score += 1.0
        reasons.append(f"fvg_aligned_{fvg_dir.lower()}")
    elif present and fvg_dir is not None:
        reasons.append(f"fvg_opposing_{fvg_dir.lower()}")

    direction_4h, kind_4h = structure(candles_4h, left, right)
    if direction_4h == direction:
        score += 2.0
        reasons.append(f"4h_agrees_{kind_4h.lower()}")
    elif direction_4h is not None:
        score -= 2.0
        reasons.append(f"4h_opposes_{direction_4h.lower()}")

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "structure": kind,
    }


def band_for(score: float, inputs: dict[str, Any] | None) -> str:
    inputs = inputs or {}
    apex = _f(inputs.get("apex_score", inputs.get("apexScore")), 9)
    good = _f(inputs.get("good_score", inputs.get("goodScore")), 7)
    if score >= apex:
        return "apex"
    if score >= good:
        return "good"
    return "base"


def sizing_for(
    band: str,
    inputs: dict[str, Any] | None,
    venue_max: float | None = None,
) -> tuple[float, float]:
    inputs = inputs or {}
    lev_tiers = inputs.get("leverage_tiers", inputs.get("leverageTiers")) or {"apex": 5, "good": 4, "base": 3}
    mgn_tiers = inputs.get("margin_pct_tiers", inputs.get("marginPctTiers")) or {"apex": 14, "good": 10, "base": 7}
    cap = int(_f(inputs.get("max_leverage", inputs.get("maxLeverage")), 5))
    leverage = int(_f(lev_tiers.get(band), 3))
    if venue_max is not None:
        cap = min(cap, int(_f(venue_max, cap)))
    leverage = max(1, min(leverage, cap))
    margin = _f(mgn_tiers.get(band), 7)
    margin = max(1.0, min(margin, _f(inputs.get("max_margin_pct", inputs.get("maxMarginPct")), 25)))
    return float(leverage), round(margin, 2)


def build_thesis(
    highs_1h: list[float],
    lows_1h: list[float],
    closes_1h: list[float],
    highs_4h: list[float],
    lows_4h: list[float],
    closes_4h: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Score Viper structure setup on single ETH (Tier B, no universe/SM gate)."""
    min_score = float(inputs.get("min_score", inputs.get("minScore", 5)))
    if len(closes_1h) < 10 or len(closes_4h) < 6:
        return None

    candles_1h = [
        {"high": high, "low": low, "close": close}
        for high, low, close in zip(highs_1h, lows_1h, closes_1h)
    ]
    candles_4h = [
        {"high": high, "low": low, "close": close}
        for high, low, close in zip(highs_4h, lows_4h, closes_4h)
    ]
    thesis = score_structure(candles_1h, candles_4h, inputs)
    if thesis is None or thesis["score"] < min_score:
        return None

    band = band_for(thesis["score"], inputs)
    leverage, margin_pct = sizing_for(band, inputs)
    thesis["band"] = band
    thesis["leverage"] = leverage
    thesis["margin_pct"] = margin_pct
    return thesis
