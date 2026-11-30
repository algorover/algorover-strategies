from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class VfiBandCrossFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vfi_length: PositiveInt = 390
    coef: PositiveFloat = 0.2
    volume_coef: PositiveFloat = 2.5
    signal_length: PositiveInt = 15
    smooth_length: PositiveInt = 3
    inter_stdev_length: PositiveInt = 90
    band_stdev_length: PositiveInt = 60
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 200


class VfiBandCrossFlip(Strategy):
    """VFI band cross flip (VB strategy).

    FMZ index 3662 (基于量价弥长计的波动力量策略VB-Strategy-Based-on-Volume-Balances.md).
    Executable Pine: buy when VFI crosses under lower vfima band; sell when VFI crosses
    over upper band; flip/scale per position state. Source TF 3h remapped to 1-HOUR with
    length fields scaled 3x (130→390, 30→90, 5→15, 20→60). Pine ``smoothVFI=false`` skips the
    3-bar VFI smooth.

    Review 2026-08-17: removed erroneous 3-bar VFI smooth when Pine smoothVFI is false.
  """

    def __init__(self, config: VfiBandCrossFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._volume_sma = SimpleMovingAverage(int(config.vfi_length))
        self._vfi_signal = ExponentialMovingAverage(int(config.signal_length))
        self._vcp_history: deque[float] = deque(maxlen=int(config.vfi_length))
        self._inter_history: deque[float] = deque(maxlen=int(config.inter_stdev_length))
        self._vfi_history: deque[float] = deque(maxlen=int(config.band_stdev_length))
        self._typical_history: deque[float] = deque(maxlen=2)
        self._prev_vave: float | None = None
        self._prev_vfi: float | None = None
        self._vfi: float | None = None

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
        if self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if buy_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if is_long:
                self._enter(OrderSide.BUY, close)
            elif not is_short:
                self._enter(OrderSide.BUY, close)
        elif sell_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            if is_short:
                self._enter(OrderSide.SELL, close)
            elif not is_long:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        typical = (high + low + close) / 3.0
        self._typical_history.append(typical)
        buy_sig = sell_sig = False
        prev_vfi = self._prev_vfi

        if len(self._typical_history) >= 2:
            prev_typical = self._typical_history[-2]
            if prev_typical > 0.0 and typical > 0.0:
                self._inter_history.append(math.log(typical) - math.log(prev_typical))

        self._volume_sma.update_raw(volume)
        vave = self._prev_vave
        self._prev_vave = float(self._volume_sma.value) if self._volume_sma.initialized else None

        inter_stdev = self._sample_stdev(self._inter_history)
        cutoff = float(self.config.coef) * inter_stdev * close if inter_stdev is not None else 0.0
        mf = typical - self._typical_history[-2] if len(self._typical_history) >= 2 else 0.0

        vcp = 0.0
        if vave is not None and vave > 0.0 and inter_stdev is not None:
            vmax = vave * float(self.config.volume_coef)
            vc = volume if volume < vmax else vmax
            if mf > cutoff:
                vcp = vc
            elif mf < -cutoff:
                vcp = -vc

        self._vcp_history.append(vcp)
        if len(self._vcp_history) == self._vcp_history.maxlen and vave is not None and vave > 0.0:
            vfi = sum(self._vcp_history) / vave
            self._vfi_signal.update_raw(vfi)
            if self._vfi_signal.initialized:
                vfima = float(self._vfi_signal.value)
                self._vfi_history.append(vfi)
                band_stdev = self._sample_stdev(self._vfi_history)
                if band_stdev is not None and prev_vfi is not None:
                    upper = vfima + band_stdev
                    lower = vfima - band_stdev
                    buy_sig = crossed_under(prev_vfi, lower, vfi, lower)
                    sell_sig = crossed_over(prev_vfi, upper, vfi, upper)
                self._prev_vfi = vfi
            self._vfi = vfi

        return buy_sig if trade else False, sell_sig if trade else False

    @staticmethod
    def _sample_stdev(values: deque[float]) -> float | None:
        if len(values) < 2:
            return None
        mean = sum(values) / len(values)
        var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return math.sqrt(var)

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
        self._volume_sma.reset()
        self._vfi_signal.reset()
        self._vcp_history.clear()
        self._inter_history.clear()
        self._vfi_history.clear()
        self._typical_history.clear()
        self._prev_vave = None
        self._prev_vfi = None
        self._vfi = None
