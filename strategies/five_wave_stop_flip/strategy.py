from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class FiveWaveStopFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wave_length: PositiveInt = 5
    stop_offset_bars: PositiveInt = 4
    warmup_days: PositiveInt = 30


class FiveWaveStopFlip(Strategy):
    """Five-wave ascending/descending pattern with stop entries.

    FMZ index 4781 (标准上涨五浪下跌五浪策略.md). Detects five rising swing highs
    (``b1>b2>...>b5``) or five falling swing lows (``s1<s2<...<s5``) using
    ``lowest``/``highest`` over ``wave_length``. Long buy-stop at ``low[4]`` or
    short sell-stop at ``high[4]``. Pine fixed qty=1 → ``instrument.min_quantity``.
    Source has no backtest period; defaults to ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: FiveWaveStopFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        wave = int(config.wave_length)
        offset = int(config.stop_offset_bars)
        self._highs: deque[float] = deque(maxlen=wave + offset + 1)
        self._lows: deque[float] = deque(maxlen=wave + offset + 1)
        self._pending_long_stop: float | None = None
        self._pending_short_stop: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _wave_signals(self) -> tuple[bool, bool] | None:
        wave = int(self.config.wave_length)
        offset = int(self.config.stop_offset_bars)
        need = wave + offset
        if len(self._highs) < need or len(self._lows) < need:
            return None
        highs = list(self._highs)
        lows = list(self._lows)
        s_vals: list[float] = []
        b_vals: list[float] = []
        for lag in range(5):
            end = len(highs) - lag
            start = end - wave
            if start < 0:
                return None
            s_vals.append(min(lows[start:end]))
            b_vals.append(max(highs[start:end]))
        up_waves = b_vals[0] > b_vals[1] > b_vals[2] > b_vals[3] > b_vals[4]
        down_waves = s_vals[0] < s_vals[1] < s_vals[2] < s_vals[3] < s_vals[4]
        return up_waves, down_waves

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        offset = int(self.config.stop_offset_bars)
        stop_low = self._lows[-offset] if len(self._lows) >= offset else None
        stop_high = self._highs[-offset] if len(self._highs) >= offset else None

        self._highs.append(high)
        self._lows.append(low)

        signals = self._wave_signals()
        if signals is None:
            return None
        up_waves, down_waves = signals

        if not trade or self._has_pending():
            return signals

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if up_waves and stop_low is not None:
            self._pending_long_stop = stop_low
            self._pending_short_stop = None
        elif down_waves and stop_high is not None:
            self._pending_short_stop = stop_high
            self._pending_long_stop = None

        if not is_long and self._pending_long_stop is not None and high >= self._pending_long_stop:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._pending_long_stop = None
        elif not is_short and self._pending_short_stop is not None and low <= self._pending_short_stop:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._pending_short_stop = None

        return signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.instrument.min_quantity, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._pending_long_stop = None
        self._pending_short_stop = None
