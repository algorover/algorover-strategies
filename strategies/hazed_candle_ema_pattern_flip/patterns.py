from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OhlcBar:
    open: float
    high: float
    low: float
    close: float


def _eq(a: float, b: float, *, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def detect_hazed_pattern_signal(
    bars: list[OhlcBar],
    *,
    ema6: float,
    show_doji: bool = True,
    show_doji_grave: bool = True,
    show_doji_dragonfly: bool = True,
    show_hammer: bool = True,
    show_hanging_man: bool = True,
    show_reversed_hammer: bool = True,
    show_falling_star: bool = True,
    show_absorption: bool = True,
    show_tweezers: bool = True,
    show_triple_inside: bool = True,
    show_three_soldiers: bool = True,
    show_three_crows: bool = True,
    show_morning_evening_stars: bool = True,
    show_golden_death_cross: bool = True,
    ma50: float | None = None,
    ma200: float | None = None,
    prev_ma50: float | None = None,
    prev_ma200: float | None = None,
) -> int:
    """Return +1 long, -1 short, or 0 from hazed-candles Pine pattern block."""

    if len(bars) < 4:
        return 0

    bar = bars[-1]
    o, h, l, c = bar.open, bar.high, bar.low, bar.close
    o1, h1, l1, c1 = bars[-2].open, bars[-2].high, bars[-2].low, bars[-2].close
    o2, h2, l2, c2 = bars[-3].open, bars[-3].high, bars[-3].low, bars[-3].close
    o3, h3, l3, c3 = bars[-4].open, bars[-4].high, bars[-4].low, bars[-4].close

    lowhigh_long_prop = 10.0
    body_prop_size = 9.0

    bar_size_h = h - c
    bar_size_l = max(o, c) - min(c, o)
    body_size_h = h - l
    if body_size_h <= 0:
        return 0

    low_body_prop = c - l
    high_body_prop = h - c
    low_half_eq = body_size_h / 2.5 < low_body_prop < body_size_h / 1.65
    high_half_eq = body_size_h / 2.5 < high_body_prop < body_size_h / 1.65
    open_close_eq = bar_size_l < body_size_h / body_prop_size

    long_sig = False
    short_sig = False

    if show_doji:
        if c <= ema6 and open_close_eq and high_body_prop and low_half_eq:
            long_sig = True
        if c > ema6 and open_close_eq and high_body_prop and low_half_eq:
            short_sig = True

    if show_doji_grave:
        long_high_body = high_body_prop > bar_size_l * lowhigh_long_prop
        open_low_eq = (c - l) < body_size_h / body_prop_size
        if c > ema6 and open_close_eq and open_low_eq and long_high_body:
            short_sig = True

    if show_doji_dragonfly:
        long_low_body = low_body_prop > bar_size_l * lowhigh_long_prop
        open_high_eq = (h - c) < body_size_h / body_prop_size
        if c <= ema6 and open_close_eq and open_high_eq and long_low_body:
            long_sig = True

    bottom_low = c - bar_size_h * 15
    bottom_high = c - bar_size_h * 1.5
    top_low = o + bar_size_l * 1.5
    top_high = o + bar_size_l * 15

    if show_hammer and ema6 > c and _eq(o, h) and bottom_low < l < bottom_high:
        long_sig = True
    if show_hanging_man and ema6 < c and _eq(o, h) and bottom_low < l < bottom_high:
        short_sig = True
    if show_reversed_hammer and ema6 > o and _eq(l, c) and top_low < h < top_high:
        long_sig = True
    if show_falling_star and ema6 < c and _eq(l, c) and top_low < h < top_high:
        short_sig = True

    bar_1 = abs(o1 - c1)
    bar_2 = abs(o2 - c2)
    bar_3 = abs(o3 - c3)
    bar_h = abs(o - c)
    bar_size_min = bar_1 * 1.2
    bar_size_f = bar_h > bar_size_min

    if show_absorption:
        if (
            bar_size_f
            and o1 > c1
            and not _eq(o1, o)
            and o3 > o2 > o1 > o
            and c > o
        ):
            long_sig = True
        if (
            bar_size_f
            and o1 < c1
            and not _eq(o1, o)
            and o3 < o2 < o1 < o
            and c < o
        ):
            short_sig = True

    if show_tweezers:
        match_lows = _eq(l1, l) or (_eq(l2, l) and _eq(o2, o1))
        if ema6 > o and match_lows and o3 > o2 > o1 > o and not _eq(l, o) and not _eq(c1, l1):
            long_sig = True
        match_highs = _eq(h1, h) or (_eq(h2, h) and _eq(o2, o1))
        if ema6 <= o and match_highs and o3 < o2 < o1 < o and not _eq(h, o) and not _eq(c1, h1):
            short_sig = True

    open_close_min = min(c, o)
    open_close_max = max(c, o)
    bar_body = open_close_max - open_close_min
    open_close_min_1 = min(c1, o1)
    open_close_max_1 = max(c1, o1)
    open_close_min_2 = min(c2, o2)
    open_close_max_2 = max(c2, o2)
    body_top_1 = max(c1, o1)
    body_low_1 = min(c1, o1)

    if show_triple_inside:
        if (
            _eq(open_close_min_2, open_close_min_1)
            and bar_1 > bar_2 * 0.4
            and bar_1 < bar_2 * 0.6
            and c > o2
            and bar_body > bar_1
            and bar_body + bar_1 < bar_2 * 2
        ):
            long_sig = True
        if (
            _eq(open_close_max_2, open_close_max_1)
            and bar_1 > bar_2 * 0.4
            and bar_1 < bar_2 * 0.6
            and c < o2
            and bar_body > bar_1
            and bar_body + bar_1 < bar_2 * 2
        ):
            short_sig = True

    if show_three_soldiers:
        if (
            ema6 > o2
            and bar_2 * 0.8 < bar_h < bar_2 * 1.2
            and bar_2 * 0.8 < bar_1 < bar_2 * 1.2
            and c > c1 > c2
            and o2 < c2
            and o1 < c1
        ):
            long_sig = True
    if show_three_crows:
        if (
            ema6 < o2
            and bar_2 * 0.8 < bar_h < bar_2 * 1.2
            and bar_2 * 0.8 < bar_1 < bar_2 * 1.2
            and c < c1 < c2
            and o2 > c2
            and o1 > c1
        ):
            short_sig = True

    if (
        show_morning_evening_stars
        and bar_body > bar_1
        and bar_2 > bar_1
        and bar_body > bar_2 * 0.5
        and open_close_min_2 > open_close_min_1
        and open_close_min > open_close_min_1
        and ema6 > c2
        and ema6 > c1
        and c > c1
        and c3 > c2 > c1
        and c > body_top_1
        and not _eq(c2, c1)
        and not _eq(o, c)
        and not _eq(o2, c2)
    ):
        long_sig = True
    if (
        show_morning_evening_stars
        and bar_body > bar_1
        and bar_2 > bar_1
        and bar_body > bar_2 * 0.5
        and open_close_max_2 < open_close_max_1
        and open_close_max < open_close_max_1
        and ema6 < c2
        and ema6 < c1
        and c < c1
        and c3 < c2 < c1
        and c < body_low_1
        and not _eq(c2, c1)
        and not _eq(o, c)
        and not _eq(o2, c2)
    ):
        short_sig = True

    if (
        show_golden_death_cross
        and ma50 is not None
        and ma200 is not None
        and prev_ma50 is not None
        and prev_ma200 is not None
    ):
        crossed = (prev_ma50 <= prev_ma200 and ma50 > ma200) or (
            prev_ma50 >= prev_ma200 and ma50 < ma200
        )
        if crossed and ma50 > ma200:
            long_sig = True
        if crossed and ma50 < ma200:
            short_sig = True

    if long_sig and not short_sig:
        return 1
    if short_sig and not long_sig:
        return -1
    return 0
