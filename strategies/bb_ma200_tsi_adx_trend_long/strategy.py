from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _Wma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._buf.append(value)
        if len(self._buf) < self.length:
            return None
        n = self.length
        num = sum((i + 1) * v for i, v in enumerate(self._buf))
        den = n * (n + 1) / 2.0
        return num / den

    def reset(self) -> None:
        self._buf.clear()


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


class _Adx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None or self._prev_low is None or self._prev_close is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class BbMa200TsiAdxTrendLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 0.382
    ma_length: PositiveInt = 200
    tsi_long: PositiveInt = 25
    tsi_short: PositiveInt = 13
    tsi_signal: PositiveInt = 52
    adx_smoothing: PositiveInt = 13
    di_length: PositiveInt = 13
    adx_key_level: PositiveFloat = 20.0
    warmup_days: PositiveInt = 90


class BbMa200TsiAdxTrendLong(Strategy):
    """Long-only custom BB breakout gated by SMA200, WMA TSI, and ADX.

    FMZ index 4518 (Bollinger-Band-Trend-Chaser.md). Buy when close is above the
    upper custom band from 5 bars ago, close[5] is above upper[6], close is at or
    above the previous SMA200, TSI is above its 52-period WMA signal, and ADX is
    between 20 and 100. Close the long on TSI crossunder signal. Short legs in
    source are defined but not wired to ``strategy.entry``. TSI uses nested WMA
    (not EMA). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. SMA200 needs 200
    daily bars; the engine window is ``backtest.days=90``, so the MA may stay
    uninitialized in the published 90-day window (Pine length is not shortened).
    """

    def __init__(self, config: BbMa200TsiAdxTrendLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 8)
        self._uppers: deque[float] = deque(maxlen=8)
        self._close_hist: deque[float] = deque(maxlen=8)
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._pc_wma1 = _Wma(int(config.tsi_long))
        self._pc_wma2 = _Wma(int(config.tsi_short))
        self._abs_wma1 = _Wma(int(config.tsi_long))
        self._abs_wma2 = _Wma(int(config.tsi_short))
        self._tsi_signal = _Wma(int(config.tsi_signal))
        self._adx = _Adx(int(config.di_length), int(config.adx_smoothing))
        self._prev_close: float | None = None
        self._prev_ma: float | None = None
        self._prev_tsi: float | None = None
        self._prev_tsi_signal: float | None = None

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
        buy, close_long = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)

    def _bands(self) -> tuple[float, float] | None:
        n = int(self.config.bb_length)
        if len(self._closes) < n:
            return None
        window = list(self._closes)[-n:]
        basis = sum(window) / n
        var = sum((v - basis) ** 2 for v in window) / n
        dev = float(self.config.bb_mult) * sqrt(var)
        return basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._ma.update_raw(close)
        self._adx.update(high, low, close)
        bands = self._bands()
        prev_price = self._prev_close
        prev_ma = self._prev_ma
        prev_tsi = self._prev_tsi
        prev_sig = self._prev_tsi_signal
        self._prev_close = close
        if bands is None:
            return None
        upper, _lower = bands
        self._uppers.append(upper)
        self._close_hist.append(close)
        tsi_value: float | None = None
        tsi_sig: float | None = None
        if prev_price is not None:
            pc = close - prev_price
            pc1 = self._pc_wma1.update(pc)
            abs1 = self._abs_wma1.update(abs(pc))
            if pc1 is not None and abs1 is not None:
                pc2 = self._pc_wma2.update(pc1)
                abs2 = self._abs_wma2.update(abs1)
                if pc2 is not None and abs2 is not None:
                    tsi_value = 0.0 if abs2 == 0.0 else 100.0 * pc2 / abs2
                    tsi_sig = self._tsi_signal.update(tsi_value)
        if self._ma.initialized:
            self._prev_ma = float(self._ma.value)
        if tsi_value is not None and tsi_sig is not None:
            self._prev_tsi = tsi_value
            self._prev_tsi_signal = tsi_sig
        if (
            not self._ma.initialized
            or not self._adx.initialized
            or tsi_value is None
            or tsi_sig is None
            or prev_ma is None
            or len(self._uppers) < 7
            or len(self._close_hist) < 7
        ):
            return None
        uppers = list(self._uppers)
        closes = list(self._close_hist)
        long1 = close > uppers[-6] and closes[-6] > uppers[-7]
        long2 = close >= prev_ma
        long3 = tsi_value > tsi_sig
        adx_val = float(self._adx.adx)
        key = float(self.config.adx_key_level)
        adx_ok = adx_val > key and adx_val < 100.0
        buy = long1 and long2 and long3 and adx_ok
        close_long = False
        if prev_tsi is not None and prev_sig is not None:
            close_long = prev_tsi >= prev_sig and tsi_value < tsi_sig
        if not trade:
            return None
        return buy, close_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-ma200-tsi-adx-trend-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-ma200-tsi-adx-trend-long', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._uppers.clear()
        self._close_hist.clear()
        self._ma.reset()
        self._pc_wma1.reset()
        self._pc_wma2.reset()
        self._abs_wma1.reset()
        self._abs_wma2.reset()
        self._tsi_signal.reset()
        self._adx.reset()
        self._prev_close = None
        self._prev_ma = None
        self._prev_tsi = None
        self._prev_tsi_signal = None
