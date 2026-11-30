from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class WavetrendHourlyChannelRiskBracketFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hourly_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 12
    slow_ema_high_length: PositiveInt = 200
    slow_ema_low_length: PositiveInt = 200
    oversold_level: int = -50
    overbought_level: int = 50
    risk_amount: PositiveFloat = 100.0
    rr_ratio: PositiveFloat = 3.0
    confirmation_bars: PositiveInt = 1
    channel_length: PositiveInt = 9
    average_length: PositiveInt = 12
    signal_length: PositiveInt = 3
    warmup_days: PositiveInt = 30


class WavetrendHourlyChannelRiskBracketFlip(Strategy):
    """Hourly EMA channel plus 1m WaveTrend momentum entries with risk brackets.

    FMZ index 4022 (Multi-Timeframe-Dynamic-Momentum-Wave-Capture-Strategy.md). Executable Pine:
    long when hourly close above 200-high EMA channel and oversold wave persists or wt cross up
    with close above 12 EMA; symmetric short. Dynamic stops from extreme and EMA channel; RR limit.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL`` with native ``1-HOUR`` filter feed.
    Risk-based qty from Pine ``riskAmount / abs(entry-stop)`` preserved.
    2026-08-18: hourly channel re-evaluated each 1m bar; require extreme low/high for stops.
    """

    def __init__(self, config: WavetrendHourlyChannelRiskBracketFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.hourly_bar_type = BarType.from_str(f"{config.instrument_id}-{config.hourly_bar_spec}")
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_high = ExponentialMovingAverage(int(config.slow_ema_high_length))
        self._slow_low = ExponentialMovingAverage(int(config.slow_ema_low_length))
        self._esa: float | None = None
        self._d: float | None = None
        self._wt1: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=int(config.signal_length))
        self._prev_wt1: float | None = None
        self._prev_wt2: float | None = None
        self._oversold_bars = 0
        self._overbought_bars = 0
        self._extreme_low: float | None = None
        self._extreme_high: float | None = None
        self._last_hourly_close: float | None = None
        self._hourly_above = False
        self._hourly_below = False
        self._tp_price = 0.0
        self._stop_price = 0.0
        self._side: str = "flat"

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.hourly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.hourly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.hourly_bar_type:
            self._on_hourly(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.hourly_bar_type:
            self._on_hourly(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._bracket_hit(high=high, low=low, long=is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_brackets()
                is_long = is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()

        if signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._extreme_low is None or not self._slow_low.initialized:
                return
            long_stop = min(self._extreme_low, float(self._slow_low.value) * 0.998)
            if long_stop >= close:
                return
            self._stop_price = long_stop
            self._tp_price = close + float(self.config.rr_ratio) * (close - long_stop)
            self._side = "long"
            self._enter_risk(OrderSide.BUY, close, long_stop)
        elif signals["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._extreme_high is None or not self._slow_high.initialized:
                return
            short_stop = max(self._extreme_high, float(self._slow_high.value) * 1.002)
            if short_stop <= close:
                return
            self._stop_price = short_stop
            self._tp_price = close - float(self.config.rr_ratio) * (short_stop - close)
            self._side = "short"
            self._enter_risk(OrderSide.SELL, close, short_stop)

    def _on_hourly(self, bar: Bar) -> None:
        self._last_hourly_close = bar.close.as_double()
        self._update_hourly_channel()

    def _update_hourly_channel(self) -> None:
        if (
            self._last_hourly_close is None
            or not self._slow_high.initialized
            or not self._slow_low.initialized
        ):
            return
        c = self._last_hourly_close
        high_val = float(self._slow_high.value)
        low_val = float(self._slow_low.value)
        if c > high_val:
            self._hourly_above = True
            self._hourly_below = False
        elif c < low_val:
            self._hourly_above = False
            self._hourly_below = True

    def _wt2(self) -> float | None:
        if self._wt1 is None or len(self._wt1_history) < self._wt1_history.maxlen:
            return None
        return sum(self._wt1_history) / len(self._wt1_history)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        ap = (h + l + c) / 3.0
        chlen = int(self.config.channel_length)
        avg = int(self.config.average_length)
        self._esa = ema_next(self._esa, ap, chlen)
        abs_dev = abs(ap - self._esa)
        self._d = ema_next(self._d, abs_dev, chlen)
        if self._esa is None or self._d is None:
            return None
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        prev_wt1 = self._wt1
        self._wt1 = ema_next(self._wt1, ci, avg)
        if self._wt1 is None:
            return None
        self._wt1_history.append(self._wt1)
        wt2 = self._wt2()
        if wt2 is None:
            return None

        prev_wt2 = self._prev_wt2
        if wt2 <= float(self.config.oversold_level):
            self._oversold_bars += 1
            self._extreme_low = l if self._extreme_low is None else min(l, self._extreme_low)
        else:
            self._oversold_bars = 0
            self._extreme_low = None
        if wt2 >= float(self.config.overbought_level):
            self._overbought_bars += 1
            self._extreme_high = h if self._extreme_high is None else max(h, self._extreme_high)
        else:
            self._overbought_bars = 0
            self._extreme_high = None

        self._fast_ema.update_raw(c)
        self._slow_high.update_raw(h)
        self._slow_low.update_raw(l)
        self._update_hourly_channel()
        if not self._fast_ema.initialized:
            self._prev_wt1 = self._wt1
            self._prev_wt2 = wt2
            return None

        wt_cross_up = (
            prev_wt1 is not None
            and prev_wt2 is not None
            and crossed_over(prev_wt1, prev_wt2, self._wt1, wt2)
        )
        wt_cross_down = (
            prev_wt1 is not None
            and prev_wt2 is not None
            and crossed_under(prev_wt1, prev_wt2, self._wt1, wt2)
        )
        self._prev_wt1 = self._wt1
        self._prev_wt2 = wt2

        if not trade:
            return None

        conf = int(self.config.confirmation_bars)
        long_ok = self._hourly_above and (
            self._oversold_bars > conf or wt_cross_up
        ) and c > float(self._fast_ema.value)
        short_ok = self._hourly_below and (
            self._overbought_bars > conf or wt_cross_down
        ) and c < float(self._fast_ema.value)
        return {"long": long_ok, "short": short_ok}

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._side == "flat":
            return False
        if long:
            return low <= self._stop_price or high >= self._tp_price
        return high >= self._stop_price or low <= self._tp_price

    def _reset_brackets(self) -> None:
        self._side = "flat"
        self._tp_price = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_risk(self, side: OrderSide, entry: float, stop: float) -> None:
        risk_per = abs(entry - stop)
        if risk_per <= 0.0:
            return
        raw = float(self.config.risk_amount) / risk_per
        assert self.instrument is not None
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.hourly_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_high.reset()
        self._slow_low.reset()
        self._esa = None
        self._d = None
        self._wt1 = None
        self._wt1_history.clear()
        self._prev_wt1 = None
        self._prev_wt2 = None
        self._oversold_bars = 0
        self._overbought_bars = 0
        self._extreme_low = None
        self._extreme_high = None
        self._last_hourly_close = None
        self._hourly_above = False
        self._hourly_below = False
        self._reset_brackets()
