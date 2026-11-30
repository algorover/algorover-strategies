from __future__ import annotations

from dataclasses import dataclass


def rma_next(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 1.0 / length
    return alpha * value + (1.0 - alpha) * prev


@dataclass(frozen=True)
class HaSupertrendBar:
    open_long: bool
    open_short: bool
    direction: int
    ha_close: float


class HaSupertrendSignal:
    """Recursive Heikin-Ashi candles and ATR-based SuperTrend flips."""

    def __init__(self, atr_period: int = 10, atr_multiplier: float = 2.7) -> None:
        if atr_period < 1:
            raise ValueError("atr_period must be positive")
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self._bars = 0
        self._prev_ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self._prev_raw_close: float | None = None
        self._prev_ha_close_for_dir: float | None = None
        self._trending_up: float | None = None
        self._trending_down: float | None = None
        self._direction = 1
        self._prev_direction = 1
        self._atr_rma: float | None = None

    def reset(self) -> None:
        self._bars = 0
        self._prev_ha_open = None
        self._prev_ha_close = None
        self._prev_raw_close = None
        self._prev_ha_close_for_dir = None
        self._trending_up = None
        self._trending_down = None
        self._direction = 1
        self._prev_direction = 1
        self._atr_rma = None

    def _heikin(self, open_: float, high: float, low: float, close: float) -> tuple[float, float, float, float]:
        ha_close = (open_ + high + low + close) / 4.0
        if self._prev_ha_open is None or self._prev_ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._prev_ha_open + self._prev_ha_close) / 2.0
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)
        return ha_open, ha_high, ha_low, ha_close

    def update(self, open_: float, high: float, low: float, close: float) -> HaSupertrendBar | None:
        ha_open, ha_high, ha_low, ha_close = self._heikin(open_, high, low, close)

        if self._prev_raw_close is not None:
            tr = max(
                ha_high - ha_low,
                abs(ha_high - self._prev_ha_close),
                abs(ha_low - self._prev_ha_close),
            )
            self._atr_rma = rma_next(self._atr_rma, tr, self.atr_period)
        else:
            self._atr_rma = None

        self._prev_ha_open = ha_open
        self._prev_ha_close = ha_close
        self._prev_raw_close = close
        self._bars += 1

        if self._atr_rma is None or self._prev_ha_close_for_dir is None:
            self._prev_ha_close_for_dir = ha_close
            return None

        ha_tr = self._atr_rma
        st_up = ((ha_high + ha_low) / 2.0) - (self.atr_multiplier * ha_tr)
        st_down = ((ha_high + ha_low) / 2.0) + (self.atr_multiplier * ha_tr)

        prev_close = self._prev_ha_close_for_dir
        lagging_up = self._trending_up
        lagging_down = self._trending_down

        if self._trending_up is None or self._trending_down is None:
            self._trending_up = st_up
            self._trending_down = st_down
        else:
            assert lagging_up is not None and lagging_down is not None
            self._trending_up = max(st_up, lagging_up) if prev_close > lagging_up else st_up
            self._trending_down = min(st_down, lagging_down) if prev_close < lagging_down else st_down

        self._prev_direction = self._direction
        if lagging_down is not None and lagging_up is not None:
            if ha_close > lagging_down:
                self._direction = 1
            elif ha_close < lagging_up:
                self._direction = -1

        change = self._direction - self._prev_direction
        open_long = change > 0
        open_short = change < 0
        self._prev_ha_close_for_dir = ha_close

        return HaSupertrendBar(
            open_long=open_long,
            open_short=open_short,
            direction=self._direction,
            ha_close=ha_close,
        )
