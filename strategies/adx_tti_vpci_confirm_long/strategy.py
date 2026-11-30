from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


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


class _Vwma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._prices: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, price: float, volume: float) -> float | None:
        self._prices.append(price)
        self._volumes.append(volume)
        if len(self._prices) < self._length:
            return None
        vol_sum = sum(self._volumes)
        if vol_sum <= 0.0:
            self.value = price
        else:
            self.value = sum(p * v for p, v in zip(self._prices, self._volumes, strict=True)) / vol_sum
        return self.value


class _SmaDeque:
    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value


class _Tti:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Vwma(fast)
        self._slow = _Vwma(slow)
        self._signal = _SmaDeque(signal)
        self.tti = 0.0
        self.signal = 0.0
        self.initialized = False

    def update(self, price: float, volume: float) -> None:
        fast_ma = self._fast.update(price, volume)
        slow_ma = self._slow.update(price, volume)
        if fast_ma is None or slow_ma is None or slow_ma == 0.0:
            return
        v_mult = (fast_ma / slow_ma) ** 2
        vefa = fast_ma * v_mult
        vesa = slow_ma / v_mult
        self.tti = vefa - vesa
        sig = self._signal.update(self.tti)
        if sig is not None:
            self.signal = sig
            self.initialized = True


class _Vpci:
    def __init__(self, long_len: int, short_len: int) -> None:
        self._vwma_long = _Vwma(long_len)
        self._sma_long = _SmaDeque(long_len)
        self._vwma_short = _Vwma(short_len)
        self._sma_short = _SmaDeque(short_len)
        self._vol_short = _SmaDeque(short_len)
        self._vol_long = _SmaDeque(long_len)
        self.value: float | None = None

    def update(self, close: float, volume: float) -> float | None:
        vwma_l = self._vwma_long.update(close, volume)
        sma_l = self._sma_long.update(close)
        vwma_s = self._vwma_short.update(close, volume)
        sma_s = self._sma_short.update(close)
        vol_s = self._vol_short.update(volume)
        vol_l = self._vol_long.update(volume)
        if None in (vwma_l, sma_l, vwma_s, sma_s, vol_s, vol_l):
            return None
        if sma_l == 0.0 or sma_s == 0.0 or vol_l == 0.0:
            return None
        vpc = vwma_l - sma_l
        vpr = vwma_s / sma_s
        vm = vol_s / vol_l
        self.value = vpc * vpr * vm
        return self.value


class _Adx:
    def __init__(self, length: int, smooth: int) -> None:
        self._length = length
        self._smooth = smooth
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._atr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        pdm = up if up > down and up > 0.0 else 0.0
        mdm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        atr = self._atr.update(tr)
        plus = self._plus.update(pdm)
        minus = self._minus.update(mdm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if atr is None or plus is None or minus is None or atr == 0.0:
            return
        pdi = 100.0 * plus / atr
        mdi = 100.0 * minus / atr
        denom = pdi + mdi
        dx = abs(pdi - mdi) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.value = 100.0 * adx_r
        self.initialized = True


class AdxTtiVpciConfirmLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    adx_threshold: PositiveFloat = 30.0
    tti_fast: PositiveInt = 13
    tti_slow: PositiveInt = 26
    tti_signal: PositiveInt = 9
    vpci_short: PositiveInt = 5
    vpci_long: PositiveInt = 25
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AdxTtiVpciConfirmLong(Strategy):
    """ADX, TTI and VPCI volume-confirmed trend entries.

    FMZ index 3997 (Multi-Indicator-Trend-Following-with-Volume-Confirmation-Strategy.md).
    Long when ADX>30, TTI above signal and VPCI>0; close all when VPCI<0.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AdxTtiVpciConfirmLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._adx = _Adx(int(config.adx_length), int(config.adx_smooth))
        self._tti = _Tti(int(config.tti_fast), int(config.tti_slow), int(config.tti_signal))
        self._vpci = _Vpci(int(config.vpci_long), int(config.vpci_short))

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
        enter_sig, exit_sig = signals
        trade_id = self.config.instrument_id
        if exit_sig and self.portfolio.is_net_long(trade_id):
            self.close_all_positions(trade_id, reduce_only=True)
        if enter_sig and not self.portfolio.is_net_long(trade_id):
            if self._has_pending():
                return
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._adx.update(high, low, close)
        self._tti.update(close, volume)
        vpci_val = self._vpci.update(close, volume)

        enter_sig = exit_sig = False
        if trade and self._adx.initialized and self._tti.initialized and vpci_val is not None:
            if self._adx.value > float(self.config.adx_threshold):
                if self._tti.tti > self._tti.signal and vpci_val > 0.0:
                    enter_sig = True
            if vpci_val < 0.0:
                exit_sig = True

        if not self._adx.initialized or not self._tti.initialized or vpci_val is None:
            return None
        return enter_sig, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx_tti_vpci_confirm_long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="adx_tti_vpci_confirm_long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._adx = _Adx(int(self.config.adx_length), int(self.config.adx_smooth))
        self._tti = _Tti(int(self.config.tti_fast), int(self.config.tti_slow), int(self.config.tti_signal))
        self._vpci = _Vpci(int(self.config.vpci_long), int(self.config.vpci_short))
