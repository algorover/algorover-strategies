from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OhlcBar:
    open: float
    high: float
    low: float
    close: float


def _abs(x: float) -> float:
    return x if x >= 0.0 else -x


def _rng(bar: OhlcBar) -> float:
    return bar.high - bar.low


def is_doji(bar: OhlcBar) -> bool:
    rng = _rng(bar)
    return (bar.close - bar.open) <= rng * 0.1 if rng else False


def is_marubozu_white(bar: OhlcBar) -> bool:
    return bar.close == bar.high and bar.open == bar.low and bar.close > bar.open


def is_hammer(bar: OhlcBar) -> bool:
    rng = _rng(bar)
    if rng <= 0.0:
        return False
    body = _abs(bar.open - bar.close)
    return (
        rng >= 3.0 * body
        and (bar.close - bar.low) / (0.001 + rng) > 0.6
        and (bar.open - bar.low) / (0.001 + rng) > 0.6
    )


def is_inverted_hammer(bar: OhlcBar) -> bool:
    rng = _rng(bar)
    if rng <= 0.0:
        return False
    body = _abs(bar.open - bar.close)
    return (
        rng >= 3.0 * body
        and (bar.high - bar.close) / (0.001 + rng) > 0.6
        and (bar.high - bar.open) / (0.001 + rng) > 0.6
    )


def is_morning_star(bars: list[OhlcBar]) -> bool:
    if len(bars) < 3:
        return False
    c2, c1, c0 = bars[-3], bars[-2], bars[-1]
    return (
        c2.close < c2.open
        and c1.close < c1.open
        and c0.close > c1.open
        and c0.open < c2.close
        and c0.open > c1.close
    )


def is_bullish_engulfing(bars: list[OhlcBar]) -> bool:
    if len(bars) < 2:
        return False
    c1, c0 = bars[-2], bars[-1]
    return (
        c1.close < c1.open
        and c0.close > c0.open
        and c0.high > c1.high
        and c0.low < c1.low
    )


def is_three_white_soldiers(bars: list[OhlcBar]) -> bool:
    if len(bars) < 3:
        return False
    c2, c1, c0 = bars[-3], bars[-2], bars[-1]
    return (
        c2.close < c2.open
        and c1.close < c1.open
        and c0.close > c0.open
        and c0.open < c2.close
        and c0.open < c1.close
        and c0.close > c1.open
    )


def is_marubozu_black(bar: OhlcBar) -> bool:
    return bar.close == bar.low and bar.open == bar.high and bar.open > bar.close


def is_hanging_man(bar: OhlcBar) -> bool:
    rng = _rng(bar)
    if rng <= 0.0:
        return False
    body = _abs(bar.open - bar.close)
    return (
        rng >= 4.0 * body
        and (bar.open - bar.close) / (0.001 + rng) > 0.6
        and (bar.high - bar.open) / (0.001 + rng) > 0.6
    )


def is_downside_tasuki_gap(bars: list[OhlcBar]) -> bool:
    if len(bars) < 2:
        return False
    c1, c0 = bars[-2], bars[-1]
    return c1.close < c1.open and c0.open > c0.close and c0.open > c1.close and c0.close < c1.open


def is_dark_cloud_cover(bars: list[OhlcBar]) -> bool:
    if len(bars) < 2:
        return False
    c1, c0 = bars[-2], bars[-1]
    mid = (c0.open + c0.high) / 2.0
    return (
        c1.close > c1.open
        and c0.close < c0.open
        and c0.close < mid
        and c0.close > c1.open
        and c0.open > c1.close
    )


def is_long_upper_shadow(bar: OhlcBar) -> bool:
    rng = _rng(bar)
    if rng <= 0.0:
        return False
    body = _abs(bar.open - bar.close)
    return (bar.high - bar.open) > 2.0 * body and (bar.high - bar.close) / (0.001 + rng) > 0.6


def is_gravestone_doji(bar: OhlcBar) -> bool:
    rng = _rng(bar)
    if rng <= 0.0:
        return False
    return is_doji(bar) and (bar.close - bar.low) / (0.001 + rng) < 0.1 and (bar.high - bar.open) / (0.001 + rng) > 0.6


def is_evening_star(bars: list[OhlcBar]) -> bool:
    if len(bars) < 3:
        return False
    c2, c1, c0 = bars[-3], bars[-2], bars[-1]
    return (
        c2.close > c2.open
        and c1.close > c1.open
        and c0.close < c1.open
        and c0.open > c2.close
        and c0.open < c1.close
    )


def is_bearish_engulfing(bars: list[OhlcBar]) -> bool:
    if len(bars) < 2:
        return False
    c1, c0 = bars[-2], bars[-1]
    return (
        c1.close > c1.open
        and c0.close < c0.open
        and c0.high > c1.high
        and c0.low < c1.low
    )


def is_three_black_crows(bars: list[OhlcBar]) -> bool:
    if len(bars) < 3:
        return False
    c2, c1, c0 = bars[-3], bars[-2], bars[-1]
    return (
        c2.close > c2.open
        and c1.close > c1.open
        and c0.close < c0.open
        and c0.open > c2.close
        and c0.open > c1.close
        and c0.close < c1.open
    )


def is_shooting_star(bar: OhlcBar) -> bool:
    rng = _rng(bar)
    if rng <= 0.0:
        return False
    body = _abs(bar.open - bar.close)
    return (
        rng >= 3.0 * body
        and (bar.high - bar.close) / (0.001 + rng) > 0.6
        and (bar.high - bar.open) / (0.001 + rng) > 0.6
    )


def is_tweezer_top(highs: list[float]) -> bool:
    if len(highs) < 20:
        return False
    current = highs[-1]
    return current == max(highs[-10:]) and current == max(highs[-20:])


def is_bullish_pattern(bars: list[OhlcBar]) -> bool:
    if not bars:
        return False
    cur = bars[-1]
    return (
        is_marubozu_white(cur)
        or is_hammer(cur)
        or is_inverted_hammer(cur)
        or is_doji(cur)
        or is_morning_star(bars)
        or is_bullish_engulfing(bars)
        or is_three_white_soldiers(bars)
        or is_marubozu_black(cur)
        or is_hanging_man(cur)
        or is_downside_tasuki_gap(bars)
        or is_dark_cloud_cover(bars)
    )


def is_bearish_pattern(bars: list[OhlcBar], highs: list[float]) -> bool:
    if not bars:
        return False
    cur = bars[-1]
    return (
        is_marubozu_black(cur)
        or is_inverted_hammer(cur)
        or is_long_upper_shadow(cur)
        or is_tweezer_top(highs)
        or is_gravestone_doji(cur)
        or is_evening_star(bars)
        or is_bearish_engulfing(bars)
        or is_three_black_crows(bars)
        or is_shooting_star(cur)
    )


def pivot_r1_s1(prev: OhlcBar) -> tuple[float, float]:
    pivot = (prev.high + prev.low + prev.close) / 3.0
    r1 = pivot * 2.0 - prev.low
    s1 = pivot * 2.0 - prev.high
    return r1, s1
