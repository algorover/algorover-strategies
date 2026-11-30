from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OhlcBar:
    open: float
    high: float
    low: float
    close: float


def _body_hi(bar: OhlcBar) -> float:
    return max(bar.close, bar.open)


def _body_lo(bar: OhlcBar) -> float:
    return min(bar.close, bar.open)


def _body(bar: OhlcBar) -> float:
    return _body_hi(bar) - _body_lo(bar)


def detect_trade_direction(
    bars: list[OhlcBar],
    *,
    body_avg: float,
    up_trend: bool,
    down_trend: bool,
    prev_up_trend: bool,
    pattern_type: str = "Both",
) -> str | None:
    """Return bullish/bearish trade direction from TV all-patterns Pine subset."""

    if len(bars) < 5 or body_avg <= 0.0:
        return None

    def b(i: int) -> OhlcBar:
        return bars[-(i + 1)]

    shadow_pct = 5.0
    doji_pct = 5.0
    factor = 2.0

    def white(bar: OhlcBar) -> bool:
        return bar.open < bar.close

    def black(bar: OhlcBar) -> bool:
        return bar.open > bar.close

    def small_body(bar: OhlcBar) -> bool:
        return _body(bar) < body_avg

    def long_body(bar: OhlcBar) -> bool:
        return _body(bar) > body_avg

    def up_shadow(bar: OhlcBar) -> float:
        return bar.high - _body_hi(bar)

    def dn_shadow(bar: OhlcBar) -> float:
        return _body_lo(bar) - bar.low

    def has_up_shadow(bar: OhlcBar) -> bool:
        body = _body(bar)
        return body > 0 and up_shadow(bar) > shadow_pct / 100.0 * body

    def has_dn_shadow(bar: OhlcBar) -> bool:
        body = _body(bar)
        return body > 0 and dn_shadow(bar) > shadow_pct / 100.0 * body

    def is_doji(bar: OhlcBar) -> bool:
        rng = bar.high - bar.low
        return rng > 0 and _body(bar) <= rng * doji_pct / 100.0

    def body_mid(bar: OhlcBar) -> float:
        return _body(bar) / 2.0 + _body_lo(bar)

    bullish: list[bool] = []
    bearish: list[bool] = []

    # Engulfing
    bullish.append(
        down_trend
        and white(b(0))
        and long_body(b(0))
        and black(b(1))
        and small_body(b(1))
        and b(0).close >= b(1).open
        and b(0).open <= b(1).close
    )
    bearish.append(
        up_trend
        and black(b(0))
        and long_body(b(0))
        and white(b(1))
        and small_body(b(1))
        and b(0).close <= b(1).open
        and b(0).open >= b(1).close
    )

    # Hammer / inverted hammer / shooting star / hanging man
    hl2 = (b(0).high + b(0).low) / 2.0
    hammer = (
        small_body(b(0))
        and _body(b(0)) > 0
        and _body_lo(b(0)) > hl2
        and dn_shadow(b(0)) >= factor * _body(b(0))
        and not has_up_shadow(b(0))
    )
    bullish.append(down_trend and hammer)
    bearish.append(up_trend and hammer)

    inv_hammer = (
        small_body(b(0))
        and _body(b(0)) > 0
        and _body_hi(b(0)) < hl2
        and up_shadow(b(0)) >= factor * _body(b(0))
        and not has_dn_shadow(b(0))
    )
    bullish.append(down_trend and inv_hammer)
    bearish.append(up_trend and inv_hammer)

    # Morning / evening star
    bullish.append(
        down_trend
        and long_body(b(2))
        and black(b(2))
        and small_body(b(1))
        and _body_hi(b(1)) < _body_lo(b(2))
        and white(b(0))
        and _body_hi(b(0)) >= body_mid(b(2))
        and _body_hi(b(0)) < _body_hi(b(2))
    )
    bearish.append(
        up_trend
        and long_body(b(2))
        and white(b(2))
        and small_body(b(1))
        and _body_lo(b(1)) > _body_hi(b(2))
        and black(b(0))
        and _body_lo(b(0)) <= body_mid(b(2))
        and _body_lo(b(0)) > _body_lo(b(2))
    )

    # Piercing / dark cloud
    bullish.append(
        down_trend
        and black(b(1))
        and long_body(b(1))
        and white(b(0))
        and b(0).open <= b(1).low
        and b(0).close > body_mid(b(1))
        and b(0).close < b(1).open
    )
    bearish.append(
        up_trend
        and white(b(1))
        and long_body(b(1))
        and black(b(0))
        and b(0).open >= b(1).high
        and b(0).close < body_mid(b(1))
        and b(0).close > b(1).open
    )

    # Harami / harami cross
    bullish.append(
        down_trend
        and long_body(b(1))
        and black(b(1))
        and white(b(0))
        and small_body(b(0))
        and b(0).high <= _body_hi(b(1))
        and b(0).low >= _body_lo(b(1))
    )
    bearish.append(
        up_trend
        and long_body(b(1))
        and white(b(1))
        and black(b(0))
        and small_body(b(0))
        and b(0).high <= _body_hi(b(1))
        and b(0).low >= _body_lo(b(1))
    )
    bullish.append(
        down_trend
        and long_body(b(1))
        and black(b(1))
        and is_doji(b(0))
        and b(0).high <= _body_hi(b(1))
        and b(0).low >= _body_lo(b(1))
    )
    bearish.append(
        up_trend
        and long_body(b(1))
        and white(b(1))
        and is_doji(b(0))
        and b(0).high <= _body_hi(b(1))
        and b(0).low >= _body_lo(b(1))
    )

    # Three white soldiers / three black crows
    bullish.append(
        long_body(b(0))
        and long_body(b(1))
        and long_body(b(2))
        and white(b(0))
        and white(b(1))
        and white(b(2))
        and b(0).close > b(1).close > b(2).close
    )
    bearish.append(
        long_body(b(0))
        and long_body(b(1))
        and long_body(b(2))
        and black(b(0))
        and black(b(1))
        and black(b(2))
        and b(0).close < b(1).close < b(2).close
    )

    # Rising / falling window
    bullish.append(up_trend and b(0).low > b(1).high)
    bearish.append(down_trend and b(0).high < b(1).low)

    # Tweezer — Pine filters both with C_UpTrend[1]
    bullish.append(
        prev_up_trend
        and abs(b(0).low - b(1).low) <= body_avg * 0.05
        and black(b(1))
        and white(b(0))
        and long_body(b(1))
    )
    bearish.append(
        prev_up_trend
        and abs(b(0).high - b(1).high) <= body_avg * 0.05
        and white(b(1))
        and black(b(0))
        and long_body(b(1))
    )

    if pattern_type in ("Bullish", "Both") and any(bullish):
        return "bullish"
    if pattern_type in ("Bearish", "Both") and any(bearish):
        return "bearish"
    return None
