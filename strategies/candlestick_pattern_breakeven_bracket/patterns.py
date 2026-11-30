from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OhlcBar:
    open: float
    high: float
    low: float
    close: float


def avg(a: float, b: float) -> float:
    return (a + b) / 2.0


def detect_signals(
    bars: list[OhlcBar],
    *,
    on_engulfing: bool,
    on_harami: bool,
    on_piercing: bool,
    on_morning_star: bool,
    on_belt_hold: bool,
    on_three_soldiers: bool,
    on_three_stars_south: bool,
    on_stick_sandwich: bool,
    on_meeting_line: bool,
    on_kicking: bool,
    on_ladder_bottom: bool,
) -> tuple[bool, bool]:
    if len(bars) < 5:
        return False, False

    def o(i: int) -> float:
        return bars[-(i + 1)].open

    def h(i: int) -> float:
        return bars[-(i + 1)].high

    def l(i: int) -> float:
        return bars[-(i + 1)].low

    def c(i: int) -> float:
        return bars[-(i + 1)].close

    bullish_engulfing = (
        on_engulfing
        and h(0) > h(1)
        and l(0) < l(1)
        and o(0) < o(1)
        and c(0) > c(1)
        and c(0) > o(0)
        and c(1) < c(2)
        and c(0) > o(1)
    )
    bearish_engulfing = (
        on_engulfing
        and h(0) > h(1)
        and l(0) < l(1)
        and o(0) > o(1)
        and c(0) < c(1)
        and c(0) < o(0)
        and c(1) > c(2)
        and c(0) < o(1)
    )
    bullish_harami = (
        on_harami
        and o(1) > c(1)
        and c(1) < c(2)
        and o(0) > c(1)
        and o(0) < o(1)
        and c(0) > c(1)
        and c(0) < o(1)
        and h(0) < h(1)
        and l(0) > l(1)
        and c(0) >= o(0)
    )
    bearish_harami = (
        on_harami
        and o(1) < c(1)
        and c(1) > c(2)
        and o(0) < c(1)
        and o(0) > o(1)
        and c(0) < c(1)
        and c(0) > o(1)
        and h(0) < h(1)
        and l(0) > l(1)
        and c(0) <= o(0)
    )
    piercing_line = (
        on_piercing
        and c(2) > c(1)
        and o(0) < l(1)
        and c(0) > avg(o(1), c(1))
        and c(0) < o(1)
    )
    dark_cloud_cover = (
        on_piercing
        and c(2) < c(1)
        and o(0) > h(1)
        and c(0) < avg(o(1), c(1))
        and c(0) > o(1)
    )
    morning_star = (
        on_morning_star
        and c(3) > c(2)
        and c(2) < o(2)
        and o(1) < c(2)
        and c(1) < c(2)
        and o(0) > o(1)
        and o(0) > c(1)
        and c(0) > c(2)
        and (o(2) - c(2)) > (c(0) - o(0))
    )
    evening_star = (
        on_morning_star
        and c(3) < c(2)
        and c(2) > o(2)
        and o(1) > c(2)
        and c(1) > c(2)
        and o(0) < o(1)
        and o(0) < c(1)
        and c(0) < c(2)
        and (c(2) - o(2)) > (o(0) - c(0))
    )
    bullish_belt_hold = (
        on_belt_hold
        and c(1) < o(1)
        and l(1) > o(0)
        and c(1) > o(0)
        and o(0) == l(0)
        and c(0) > avg(c(0), o(0))
    )
    bearish_belt_hold = (
        on_belt_hold
        and c(1) > o(1)
        and h(1) < o(0)
        and c(1) < o(0)
        and o(0) == h(0)
        and c(0) < avg(c(0), o(0))
    )
    three_white_soldiers = (
        on_three_soldiers
        and c(3) < o(3)
        and o(2) < c(3)
        and c(2) > avg(c(2), o(2))
        and o(1) > o(2)
        and o(1) < c(2)
        and c(1) > avg(c(1), o(1))
        and o(0) > o(1)
        and o(0) < c(1)
        and c(0) > avg(c(0), o(0))
        and h(1) > h(2)
        and h(0) > h(1)
    )
    three_black_crows = (
        on_three_soldiers
        and c(3) > o(3)
        and o(2) > c(3)
        and c(2) < avg(c(2), o(2))
        and o(1) < o(2)
        and o(1) > c(2)
        and c(1) < avg(c(1), o(1))
        and o(0) < o(1)
        and o(0) > c(1)
        and c(0) < avg(c(0), o(0))
        and l(1) < l(2)
        and l(0) < l(1)
    )
    three_stars_in_the_south = (
        on_three_stars_south
        and o(3) > c(3)
        and o(2) > c(2)
        and o(2) == h(2)
        and o(1) > c(1)
        and o(1) < o(2)
        and o(1) > c(2)
        and l(1) > l(2)
        and o(1) == h(1)
        and o(0) > c(0)
        and o(0) < o(1)
        and o(0) > c(1)
        and o(0) == h(0)
        and c(0) == l(0)
        and c(0) >= l(1)
    )
    stick_sandwich = (
        on_stick_sandwich
        and o(2) > c(2)
        and o(1) > c(2)
        and o(1) < c(1)
        and o(0) > c(1)
        and o(0) > c(0)
        and c(0) == c(2)
    )
    bullish_ml = (
        on_meeting_line
        and o(2) > c(2)
        and o(1) > c(1)
        and c(1) == c(0)
        and o(0) < c(0)
        and o(1) >= h(0)
    )
    bearish_ml = (
        on_meeting_line
        and o(2) < c(2)
        and o(1) < c(1)
        and c(1) == c(0)
        and o(0) > c(0)
        and o(1) <= l(0)
    )
    bullish_kicking = (
        on_kicking
        and o(1) > c(1)
        and o(1) == h(1)
        and c(1) == l(1)
        and o(0) > o(1)
        and o(0) == l(0)
        and c(0) == h(0)
        and (c(0) - o(0)) > (o(1) - c(1))
    )
    bearish_kicking = (
        on_kicking
        and o(1) < c(1)
        and o(1) == l(1)
        and c(1) == h(1)
        and o(0) < o(1)
        and o(0) == h(0)
        and c(0) == l(0)
        and (o(0) - c(0)) > (c(1) - o(1))
    )
    ladder_bottom = (
        on_ladder_bottom
        and o(4) > c(4)
        and o(3) > c(3)
        and o(3) < o(4)
        and o(2) > c(2)
        and o(2) < o(3)
        and o(1) > c(1)
        and o(1) < o(2)
        and o(0) < c(0)
        and o(0) > o(1)
        and l(4) > l(3)
        and l(3) > l(2)
        and l(2) > l(1)
    )

    signal_up = any(
        (
            bullish_engulfing,
            bullish_harami,
            piercing_line,
            morning_star,
            bullish_belt_hold,
            three_white_soldiers,
            three_stars_in_the_south,
            stick_sandwich,
            bullish_ml,
            bullish_kicking,
            ladder_bottom,
        ),
    )
    signal_down = any(
        (
            bearish_engulfing,
            bearish_harami,
            dark_cloud_cover,
            evening_star,
            bearish_belt_hold,
            three_black_crows,
            bearish_ml,
            bearish_kicking,
        ),
    )
    return signal_up, signal_down
