from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _SimpleMa:
    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)

    def reset(self) -> None:
        self._values.clear()


class _Ema:
    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self.value = src
            return None
        self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _Wma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._values: deque[float] = deque(maxlen=length)

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._length:
            return None
        weights = range(1, self._length + 1)
        return sum(v * w for v, w in zip(self._values, weights)) / sum(weights)

    def reset(self) -> None:
        self._values.clear()


class _HullMa:
    def __init__(self, length: int) -> None:
        half = max(1, length // 2)
        root = max(1, round(sqrt(length)))
        self._inner = _Wma(half)
        self._outer = _Wma(length)
        self._final = _Wma(root)

    def update(self, src: float) -> float | None:
        inner = self._inner.update(src)
        if inner is None:
            return None
        outer = self._outer.update(src)
        if outer is None:
            return None
        return self._final.update(2.0 * inner - outer)

    def reset(self) -> None:
        self._inner.reset()
        self._outer.reset()
        self._final.reset()


class WilderVolatilityTrailCrossFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_multiplier: PositiveFloat = 3.0
    atr_length: PositiveInt = 7
    atr_ma_type: str = "RMA"
    trail_price_mode: str = "close"
    warmup_days: PositiveInt = 30


class WilderVolatilityTrailCrossFlip(Strategy):
    """Wilder volatility trailing stop cross long/short flip.

    FMZ index 5524 (适应性趋势跟踪止损策略Adaptive-Trend-Tracking-Stop-Loss-Strategy.md).
    Executable Pine: ``upperTrail``/``lowerTrail`` from ATR-smoothed TR with configurable
    MA type; ``TS`` flips between prior trails; ``crossover(close, TS)`` long and
    ``crossunder(close, TS)`` short. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    Pine ``strategy(...)`` omits ``default_qty_type``/``default_qty_value`` → v4
    implicit ``fixed qty=1``; sizing uses ``instrument.min_quantity`` (per
    2026-08-19 4527 incident: ``notional_fraction`` on a 1m HF flip inflates
    fees/losses to equity scale).

    Changelog 2026-08-21: TS seeds at 0.0 like Pine ``float TS = 0``.
    """

    def __init__(self, config: WilderVolatilityTrailCrossFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr_ma = self._build_atr_ma(str(config.atr_ma_type), int(config.atr_length))
        self._low_prices: deque[float] = deque(maxlen=int(config.atr_length))
        self._high_prices: deque[float] = deque(maxlen=int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_trail: float | None = None
        self._prev_upper_trail: float | None = None
        self._prev_lower_trail: float | None = None
        self._ts = 0.0

    @staticmethod
    def _build_atr_ma(kind: str, length: int):
        if kind == "EMA":
            return _Ema(length)
        if kind == "SMA":
            return _SimpleMa(length)
        if kind == "HULL":
            return _HullMa(length)
        return _WilderRma(length)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if buy_sig is None or self._has_pending():
            return
        if not buy_sig and not sell_sig:
            return
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if buy_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif sell_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | tuple[None, None]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_trail = self._prev_trail

        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr_val = self._atr_ma.update(tr)
        if self.config.trail_price_mode == "high-low":
            self._low_prices.append(low)
            self._high_prices.append(high)
        else:
            self._low_prices.append(close)
            self._high_prices.append(close)
        if atr_val is None or len(self._low_prices) < int(self.config.atr_length):
            self._prev_close = close
            return None, None

        upper_trail = min(self._low_prices) + float(self.config.atr_multiplier) * atr_val
        lower_trail = max(self._high_prices) - float(self.config.atr_multiplier) * atr_val

        prior_ts = self._ts
        if self._prev_upper_trail is not None and self._prev_lower_trail is not None:
            if close < prior_ts:
                self._ts = self._prev_upper_trail
            elif close > prior_ts:
                self._ts = self._prev_lower_trail

        buy_sig = False
        sell_sig = False
        if prev_close is not None and prev_trail is not None:
            buy_sig = _crossed_over(prev_close, prev_trail, close, self._ts)
            sell_sig = _crossed_under(prev_close, prev_trail, close, self._ts)

        self._prev_upper_trail = upper_trail
        self._prev_lower_trail = lower_trail
        self._prev_close = close
        self._prev_trail = self._ts
        if not trade:
            return None, None
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        return self.instrument.min_quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr_ma.reset()
        self._low_prices.clear()
        self._high_prices.clear()
        self._prev_close = None
        self._prev_trail = None
        self._prev_upper_trail = None
        self._prev_lower_trail = None
        self._ts = 0.0
