"""Marlin thesis math — order-book imbalance momentum without L2 or smart-money."""

from __future__ import annotations

from typing import Any

DEFAULT_LEVELS_N = 10
DEFAULT_IMBALANCE_MIN = 1.5
DEFAULT_IMBALANCE_STRONG = 2.5
DEFAULT_MOM_MIN_PCT = 0.1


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


def price_move_pct(closes: list[float], n_bars: int = 1) -> float:
    if len(closes) < n_bars + 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old <= 0:
        return 0.0
    return ((new - old) / old) * 100.0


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
    return ((recent - earlier) / earlier) * 100.0


def book_imbalance_proxy(
    closes: list[float],
    opens: list[float],
    volumes: list[float],
    levels_n: int = DEFAULT_LEVELS_N,
) -> tuple[float | None, float, float]:
    """Proxy L2 bid/ask depth with bullish vs bearish bar volume over recent 5m bars."""
    if len(closes) < levels_n or len(opens) < levels_n or len(volumes) < levels_n:
        return None, 0.0, 0.0

    bid_depth = 0.0
    ask_depth = 0.0
    for close, open_, volume in zip(closes[-levels_n:], opens[-levels_n:], volumes[-levels_n:], strict=True):
        if close >= open_:
            bid_depth += volume
        else:
            ask_depth += volume

    if bid_depth <= 0 and ask_depth <= 0:
        return None, bid_depth, ask_depth
    if ask_depth <= 0:
        return float("inf"), bid_depth, ask_depth
    return bid_depth / ask_depth, bid_depth, ask_depth


def imbalance_direction(ratio: float | None, imbalance_min: float) -> str | None:
    if ratio is None or imbalance_min <= 0:
        return None
    if ratio >= imbalance_min:
        return "LONG"
    if ratio <= (1.0 / imbalance_min):
        return "SHORT"
    return None


def build_thesis(
    closes_5m: list[float],
    opens_5m: list[float],
    volumes_5m: list[float],
    closes_15m: list[float],
    lows_4h: list[float],
    highs_4h: list[float],
    lows_1d: list[float],
    highs_1d: list[float],
    inputs: dict[str, Any],
) -> dict[str, Any] | None:
    """Marlin order-book imbalance momentum with trend gates replacing smart money."""
    levels_n = int(inputs.get("levels_n", inputs.get("levelsN", DEFAULT_LEVELS_N)))
    imb_min = float(inputs.get("imbalance_min", inputs.get("imbalanceMin", DEFAULT_IMBALANCE_MIN)))
    imb_strong = float(inputs.get("imbalance_strong", inputs.get("imbalanceStrong", DEFAULT_IMBALANCE_STRONG)))
    mom_min = float(inputs.get("mom_min_pct", inputs.get("momMinPct", DEFAULT_MOM_MIN_PCT)))
    trend_lookback = int(inputs.get("trend_lookback", inputs.get("trendLookback", 6)))
    strong_structure = float(inputs.get("strong_structure", inputs.get("strongStructure", 0.8)))

    if len(closes_15m) < 2 or len(closes_5m) < 2:
        return None

    ratio, bid_depth, ask_depth = book_imbalance_proxy(closes_5m, opens_5m, volumes_5m, levels_n)
    direction = imbalance_direction(ratio, imb_min)
    if direction is None:
        return None

    mom_15m = price_move_pct(closes_15m, 1)
    if direction == "LONG" and mom_15m < mom_min:
        return None
    if direction == "SHORT" and mom_15m > -mom_min:
        return None

    if len(lows_4h) < trend_lookback or len(highs_4h) < trend_lookback:
        return None
    trend_4h, strength_4h = trend_structure(lows_4h, highs_4h, trend_lookback)
    if trend_4h == "NEUTRAL":
        return None
    if (direction == "LONG" and trend_4h != "BULLISH") or (direction == "SHORT" and trend_4h != "BEARISH"):
        return None

    if len(lows_1d) < trend_lookback or len(highs_1d) < trend_lookback:
        return None
    trend_1d, strength_1d = trend_structure(lows_1d, highs_1d, trend_lookback)
    if trend_1d == "NEUTRAL":
        return None
    if (direction == "LONG" and trend_1d != "BULLISH") or (direction == "SHORT" and trend_1d != "BEARISH"):
        return None

    mom_5m = price_move_pct(closes_5m, 1)
    vol_pct = volume_trend(volumes_5m)
    disp_ratio = 99.0 if ratio == float("inf") else round(ratio, 3)

    score = 0.0
    reasons: list[str] = []

    score += 2.0
    reasons.append(f"book_imbalance_{disp_ratio}x")
    strong = (ratio == float("inf")) or (
        direction == "LONG" and ratio is not None and ratio >= imb_strong
    ) or (direction == "SHORT" and ratio is not None and ratio <= (1.0 / imb_strong))
    if strong:
        score += 1.0
        reasons.append("imbalance_strong")

    score += 2.0
    reasons.append(f"mom_15m_{mom_15m:+.2f}%")
    if (direction == "LONG" and mom_5m > 0) or (direction == "SHORT" and mom_5m < 0):
        score += 1.0
        reasons.append(f"mom_5m_aligned_{mom_5m:+.2f}%")

    score += 2.0
    reasons.append(f"trend_4h_{trend_4h.lower()}_{strength_4h:.0%}")
    if strength_4h >= strong_structure:
        score += 0.5
        reasons.append("trend_4h_strong")

    score += 1.0
    reasons.append(f"trend_1d_{trend_1d.lower()}_{strength_1d:.0%}")
    if strength_1d >= strong_structure:
        score += 0.5
        reasons.append("trend_1d_strong")

    if vol_pct > 10:
        score += 1.0
        reasons.append(f"vol_rising_{vol_pct:+.0f}%")

    return {
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "imbalance_ratio": disp_ratio,
        "bid_depth": round(bid_depth, 2),
        "ask_depth": round(ask_depth, 2),
        "mom_15m_pct": round(mom_15m, 3),
        "mom_5m_pct": round(mom_5m, 3),
        "volume_trend_pct": round(vol_pct, 2),
    }
