from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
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


class _RsiWilder:
    def __init__(self, length: int) -> None:
        self._up = _WilderRma(length)
        self._down = _WilderRma(length)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self._prev is None:
            self._prev = src
            return None
        change = src - self._prev
        self._prev = src
        up = self._up.update(max(change, 0.0))
        down = self._down.update(-min(change, 0.0))
        if up is None or down is None:
            return None
        if down == 0.0:
            self.value = 100.0
        elif up == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + up / down)
        return self.value


def _wma_last(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights)) / sum(weights)


def _hma_on_series(series: deque[float], period: int) -> float | None:
    half = max(1, period // 2)
    sqrt_len = max(1, round(sqrt(period)))
    if len(series) < period:
        return None
    raw: list[float] = []
    items = list(series)
    for end in range(period, len(items) + 1):
        segment = deque(items[end - period : end], maxlen=period)
        wma_half = _wma_last(segment, half)
        wma_full = _wma_last(segment, period)
        if wma_half is None or wma_full is None:
            continue
        raw.append(2.0 * wma_half - wma_full)
    if len(raw) < sqrt_len:
        return None
    return _wma_last(deque(raw[-sqrt_len:], maxlen=sqrt_len), sqrt_len)


def _vwma_last(values: deque[float], volumes: deque[float], period: int) -> float | None:
    if len(values) < period or len(volumes) < period:
        return None
    v = list(values)[-period:]
    vol = list(volumes)[-period:]
    denom = sum(vol)
    if denom <= 0.0:
        return sum(v) / len(v)
    return sum(x * w for x, w in zip(v, vol)) / denom


class CmoRmiThrsiComboFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cmo_length: PositiveInt = 9
    rmi_length: PositiveInt = 30
    rmi_momentum: PositiveInt = 25
    ma_length: PositiveInt = 7
    rsi_length: PositiveInt = 14
    chande_buy_line: float = 0.0
    chande_sell_line: float = 0.0
    combo_buy_line: float = 0.0
    combo_sell_line: float = 0.0
    warmup_days: PositiveInt = 60


class CmoRmiThrsiComboFlip(Strategy):
    """Chande MO crossover with aligned multi-RSI/RMI combo entries.

    FMZ index 3749 (Multi-Momentum-Indicators-Combo-Strategy.md). Long when CMO
    crosses above the buy line while THRSI, DEVWRSI, TERSI, centered RMI, and
    RMI*THRSI are all below their buy lines; short on the mirrored crossunder.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-17: ``rmirsi`` uses raw triple-HMA RSI (Pine ``thrsi``),
    not the scaled ``thrsi1`` line.
    """

    def __init__(self, config: CmoRmiThrsiComboFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = 300
        self._closes: deque[float] = deque(maxlen=hist)
        self._volumes: deque[float] = deque(maxlen=hist)
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._hma1_hist: deque[float] = deque(maxlen=hist)
        self._hma2_hist: deque[float] = deque(maxlen=hist)
        self._gain_sum: deque[float] = deque(maxlen=int(config.cmo_length))
        self._loss_sum: deque[float] = deque(maxlen=int(config.cmo_length))
        self._rmi_up = _WilderRma(int(config.rmi_length))
        self._rmi_down = _WilderRma(int(config.rmi_length))
        self._rsi = _RsiWilder(int(config.rsi_length))
        self._dev_ema1: float | None = None
        self._dev_ema2: float | None = None
        self._ter_ema1: float | None = None
        self._ter_ema2: float | None = None
        self._ter_ema3: float | None = None
        self._prev_cmo: float | None = None
        self._cmo = 0.0
        self._thrsi1 = 0.0
        self._devwrsi = 0.0
        self._tersi = 0.0
        self._rmi3 = 0.0
        self._rmirsi = 0.0
        self._pending_flip: int | None = None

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
        if signals is not None:
            long_sig, short_sig = signals
            if long_sig:
                self._pending_flip = 1
            elif short_sig:
                self._pending_flip = -1
        # 交叉信号只出现一根 K 线，平仓及订单等待期间保留目标方向。
        if self._pending_flip is None or self._cancel_conflicting_orders(self._pending_flip):
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._pending_flip == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if is_long or self._enter(OrderSide.BUY, close):
                self._pending_flip = None
        else:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if is_short or self._enter(OrderSide.SELL, close):
                self._pending_flip = None

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = max(bar.volume.as_double(), 0.0)
        mom_len = int(self.config.rmi_momentum)
        if len(self._closes) >= mom_len:
            chg = close - self._closes[-mom_len]
            up = self._rmi_up.update(max(chg, 0.0))
            down = self._rmi_down.update(-min(chg, 0.0))
        else:
            up = down = None
        if self._closes:
            bar_change = close - self._closes[-1]
            self._gain_sum.append(max(bar_change, 0.0))
            self._loss_sum.append(max(-bar_change, 0.0))
        self._closes.append(close)
        self._volumes.append(volume)
        rsi_val = self._rsi.update(close)
        if rsi_val is not None:
            self._rsi_hist.append(rsi_val)
        if (
            len(self._gain_sum) < int(self.config.cmo_length)
            or up is None
            or down is None
            or rsi_val is None
        ):
            return None
        sm1 = sum(self._gain_sum)
        sm2 = sum(self._loss_sum)
        denom = sm1 + sm2
        prev_cmo = self._cmo
        self._cmo = 0.0 if denom == 0.0 else 100.0 * (sm1 - sm2) / denom
        if down == 0.0:
            self._rmi3 = 0.0 if up == 0.0 else 50.0
        elif up == 0.0:
            self._rmi3 = -50.0
        else:
            self._rmi3 = 100.0 - 100.0 / (1.0 + up / down) - 50.0
        ma = int(self.config.ma_length)
        h1 = _hma_on_series(self._rsi_hist, ma)
        if h1 is not None:
            self._hma1_hist.append(h1)
        h2 = _hma_on_series(self._hma1_hist, ma) if self._hma1_hist else None
        if h2 is not None:
            self._hma2_hist.append(h2)
        h3 = _hma_on_series(self._hma2_hist, ma) if self._hma2_hist else None
        if h3 is None:
            return None
        raw_thrsi = h3
        self._thrsi1 = (raw_thrsi - 50.0) * 10.0
        vw = _vwma_last(self._rsi_hist, self._volumes, ma)
        if vw is None:
            return None
        self._dev_ema1 = ema_next(self._dev_ema1, vw, ma)
        self._dev_ema2 = ema_next(self._dev_ema2, self._dev_ema1, ma)
        self._devwrsi = (self._dev_ema2 - 50.0) * 5.0
        self._ter_ema1 = ema_next(self._ter_ema1, rsi_val, ma)
        self._ter_ema2 = ema_next(self._ter_ema2, self._ter_ema1, ma)
        self._ter_ema3 = ema_next(self._ter_ema3, self._ter_ema2, ma)
        self._tersi = (self._ter_ema3 - 50.0) * 10.0
        self._rmirsi = raw_thrsi * self._rmi3 / 25.0
        buy = float(self.config.combo_buy_line)
        sell = float(self.config.combo_sell_line)
        cmo_buy = float(self.config.chande_buy_line)
        cmo_sell = float(self.config.chande_sell_line)
        long_cmo = prev_cmo is not None and crossed_over(prev_cmo, cmo_buy, self._cmo, cmo_buy)
        short_cmo = prev_cmo is not None and crossed_under(prev_cmo, cmo_sell, self._cmo, cmo_sell)
        self._prev_cmo = self._cmo
        long_sig = (
            long_cmo
            and self._rmirsi < buy
            and self._rmi3 < buy
            and self._tersi < buy
            and self._devwrsi < buy
            and self._thrsi1 < buy
        )
        short_sig = (
            short_cmo
            and self._rmirsi > sell
            and self._rmi3 > sell
            and self._tersi > sell
            and self._devwrsi > sell
            and self._thrsi1 > sell
        )
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _cancel_conflicting_orders(self, desired: int) -> bool:
        """交叉方向改变或已有仓位时撤旧开仓单，等待撤单确认。"""
        trade_id = self.config.instrument_id
        has_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*orders, *inflight)}.values())
        for order in pending:
            if order.is_reduce_only:
                continue
            if (order.side != side or has_position) and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _qty(self, price: float):
        """通过共享 V3 sizing 计算开仓量；平仓路径继续使用实际持仓量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="cmo-rmi-thrsi-combo-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="cmo-rmi-thrsi-combo-flip",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        self._rsi_hist.clear()
        self._hma1_hist.clear()
        self._hma2_hist.clear()
        self._gain_sum.clear()
        self._loss_sum.clear()
        self._rmi_up = _WilderRma(int(self.config.rmi_length))
        self._rmi_down = _WilderRma(int(self.config.rmi_length))
        self._rsi = _RsiWilder(int(self.config.rsi_length))
        self._dev_ema1 = self._dev_ema2 = None
        self._ter_ema1 = self._ter_ema2 = self._ter_ema3 = None
        self._prev_cmo = None
        self._cmo = 0.0
        self._pending_flip = None
