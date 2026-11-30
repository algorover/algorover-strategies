from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RelativeVolAtrStabilityLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_vol_length: PositiveInt = 14
    atr_trail_length: PositiveInt = 14
    atr_trail_mult: PositiveFloat = 2.0
    volume_sma_length: PositiveInt = 20
    volume_mult: PositiveFloat = 1.5
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class RelativeVolAtrStabilityLong(Strategy):
    """Relative volume spike + ATR stability band long with ATR trail stop.

    FMZ index 4962 (相对量价策略Relative-Volume-Price-Strategy.md). Executable
    Pine: long when ``volume > sma(volume,20)*1.5`` and current ATR is within
    ``avg(ATR) +/- stdev(ATR)``; ratcheting trail stop at ``low - 2*ATR``;
    exit when ``low <= stop``. Pyramiding adds on repeat signals. Distinct from
    ``relative_vol_low_vol_trail_long`` (bullish candle + low-vol Bollinger gate
    + engulfing exit). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: RelativeVolAtrStabilityLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        vol_len = int(config.atr_vol_length)
        self._atr_vol = AverageTrueRange(vol_len)
        self._atr_trail = AverageTrueRange(int(config.atr_trail_length))
        self._atr_history: deque[float] = deque(maxlen=vol_len)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_sma_length))
        self._stop_price = 0.0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            if low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                is_long = False
            else:
                candidate = low - signals["atr_trail"]
                self._stop_price = max(self._stop_price, candidate)
        if self._has_pending():
            return
        if signals["entry_long"]:
            if not is_long:
                self._enter(OrderSide.BUY, close)
                self._stop_price = low - signals["atr_trail"]
            elif is_long:
                self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool):
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        volume = bar.volume.as_double()
        self._atr_vol.update_raw(h, l, c)
        self._atr_trail.update_raw(h, l, c)
        self._volumes.append(volume)
        vol_len = int(self.config.atr_vol_length)
        vol_sma_len = int(self.config.volume_sma_length)
        if not self._atr_vol.initialized or not self._atr_trail.initialized:
            return None
        atr_vol = float(self._atr_vol.value)
        self._atr_history.append(atr_vol)
        if len(self._atr_history) < vol_len or len(self._volumes) < vol_sma_len:
            return None
        atr_values = list(self._atr_history)
        avg_atr = sum(atr_values) / vol_len
        stdev_atr = math.sqrt(sum((x - avg_atr) ** 2 for x in atr_values) / vol_len)
        in_band = (atr_vol < avg_atr + stdev_atr) and (atr_vol > avg_atr - stdev_atr)
        avg_vol = sum(self._volumes) / vol_sma_len
        rel_vol = avg_vol * float(self.config.volume_mult)
        entry_long = volume > rel_vol and in_band
        atr_trail = float(self._atr_trail.value) * float(self.config.atr_trail_mult)
        if not trade:
            return None
        return {"entry_long": entry_long, "atr_trail": atr_trail}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr_vol.reset()
        self._atr_trail.reset()
        self._atr_history.clear()
        self._volumes.clear()
        self._stop_price = 0.0
