# 原始逻辑作者：kruskakli。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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

STRATEGY_SLUG = "m-h-pee-indicators"


class StockPeeTrendSelectorConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    indicator: str
    trend_length: PositiveInt
    tcf_length: PositiveInt
    major_length: PositiveInt
    minor_length: PositiveInt
    atr_length: PositiveInt
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close




class PeeTrendSelector:
    """按源开关计算 TDI、TCF、TTF 或 TII。四种输出均为多仓开平。"""

    def __init__(self,cfg: StockPeeTrendSelectorConfig) -> None:
        if cfg.indicator not in ("TDI","TCF","TTF","TII"):
            raise ValueError("Unsupported trend indicator")
        self.cfg=cfg
        self.atr=WilderAtr(cfg.atr_length)
        self._closes: deque[float]=deque(maxlen=max(cfg.trend_length+1,cfg.major_length))
        self._momentum: deque[float]=deque(maxlen=2*cfg.trend_length)
        self._tcf: deque[float]=deque(maxlen=cfg.tcf_length)
        self._negative_run=0.0
        self._highs: deque[float]=deque(maxlen=cfg.trend_length)
        self._lows: deque[float]=deque(maxlen=cfg.trend_length)
        self._extremes: deque[tuple[float,float]]=deque(maxlen=cfg.trend_length+1)
        self._deviations: deque[float]=deque(maxlen=cfg.minor_length)
        self._prior: float | None=None

    def update(self,close: float,high: float,low: float) -> tuple[bool,bool]:
        previous=self._closes[-1] if self._closes else None
        self._closes.append(close)
        self.atr.update(high,low,close)
        if self.cfg.indicator=="TDI":
            return self._tdi(close)
        if self.cfg.indicator=="TCF":
            return self._continuation(close,previous)
        if self.cfg.indicator=="TTF":
            return self._trend_trigger(high,low)
        return self._intensity(close)

    def _cross(self,value: float | None,upper: float,lower: float) -> tuple[bool,bool]:
        old,self._prior=self._prior,value
        if old is None or value is None:
            return False,False
        return old<=upper<value, old>=lower>value

    def _tdi(self,close: float) -> tuple[bool,bool]:
        length=self.cfg.trend_length
        if len(self._closes)<length+1:
            return False,False
        self._momentum.append(close-self._closes[-length-1])
        if len(self._momentum)<2*length:
            return False,False
        recent=list(self._momentum)[-length:]
        direction=sum(recent)
        tdi=abs(direction)-sum(abs(value) for value in self._momentum)+sum(abs(value) for value in recent)
        return self._cross(direction-tdi,0,0)

    def _continuation(self,close: float,previous: float | None) -> tuple[bool,bool]:
        if previous is None:
            return False,False
        change=close-previous
        self._negative_run=self._negative_run-change if change<0 else 0.0
        self._tcf.append(max(change,0)-self._negative_run)
        if len(self._tcf)<self._tcf.maxlen:
            return False,False
        strength=sum(self._tcf)
        return strength>0,strength<0

    def _trend_trigger(self,high: float,low: float) -> tuple[bool,bool]:
        self._highs.append(high)
        self._lows.append(low)
        current_high,current_low=max(self._highs),min(self._lows)
        self._extremes.append((current_high,current_low))
        prior_high,prior_low=self._extremes[0] if len(self._extremes)==self._extremes.maxlen else (0.,0.)
        buy=current_high-prior_low
        sell=prior_high-current_low
        value=200*(buy-sell)/(buy+sell) if buy+sell else None
        return self._cross(value,100,-100)

    def _intensity(self,close: float) -> tuple[bool,bool]:
        length=self.cfg.major_length
        average=sum(list(self._closes)[-length:])/length if len(self._closes)>=length else 0.0
        self._deviations.append(close-average)
        absolute=sum(abs(value) for value in self._deviations)
        intensity=100*sum(max(value,0) for value in self._deviations)/absolute if absolute else None
        return self._cross(intensity,80,80)


class StockPeeTrendSelector(Strategy):
    def __init__(self, config: StockPeeTrendSelectorConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        super().__init__(config)
        self.instrument = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        if bar.bar_type != self.config.bar_type or bar.ts_event <= self._last_bar_ns:
            return
        price = float(bar.close)
        if not isfinite(price) or price <= 0:
            return
        self._last_bar_ns = bar.ts_event
        enter, exit_signal = self._signal.update(price,float(bar.high),float(bar.low))
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if positions and (
            exit_signal or any(
                price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100)
                for position in positions
            )
        ):
            self._exit_latched = True
            self._entry_blocked = enter

        if self._exit_latched:
            if working or inflight:
                # 先撤仍在工作的开仓单。撤单与成交竞态结束后再读取实际仓位。
                for order in working:
                    if not order.is_reduce_only and order.client_order_id not in self._cancel_requested:
                        self._cancel_requested.add(order.client_order_id)
                        self.cancel_order(order)
                return
            if positions:
                if not self._close_requested:
                    self._close_requested = True
                    for position in positions:
                        self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
            self._close_requested = False
            self._cancel_requested.clear()
            return
        if positions or working or inflight:
            return
        if enter and not self._entry_blocked:
            # 每个连续信号只提交一次。定量拒绝、订单拒绝或安全退出后需等待信号复位。
            self._entry_blocked = True
            self._submit_entry(price)

    def _submit_entry(self, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 源取风险上限与名义上限两者较小，点值使用标的合约乘数。
            atr = self._signal.atr.value
            point_value = float(instrument.multiplier)
            if atr is None:
                budget = snapshot.current_equity * float(self.config.leverage) * float(self.config.order_fraction)
                size_multiplier = price * point_value / budget if budget > 0 else 1.0
            else:
                atr_in_cash = atr * point_value
                size_multiplier = min(1.0, price / atr_in_cash) if atr_in_cash > 0 else 1.0
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(
                    int(raw) if self.config.instrument_id.venue.value == "ALPACA" else raw,
                    round_down=True,
                ),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error,
            )
            return
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": float(quantity),
            },
        )
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = PeeTrendSelector(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            self.on_order_rejected(event)

    def on_order_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only:
                # 未完成的平仓可在下一根按当时的实际余量重试。
                self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
