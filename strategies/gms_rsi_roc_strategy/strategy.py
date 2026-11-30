# SPDX-License-Identifier: MPL-2.0
# © GlobalMarketSignals
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

from collections import deque
import json
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId, PositionId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "gms-rsi-roc-strategy"


class RsiRocMeanReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    direction: str = 'Both'
    mode: str = 'Both'
    trend_filter: str = 'Above'
    rsi_length: PositiveInt = 14
    rsi_lower: PositiveFloat = 30.0
    rsi_upper: PositiveFloat = 70.0
    roc_length: PositiveInt = 14
    roc_lower: float = -1.0
    roc_upper: float = 1.0
    long_length: PositiveInt = 5
    short_length: PositiveInt = 5
    trend_length: PositiveInt = 200
    use_profit: bool = True
    use_stop: bool = True
    source_take_pct: PositiveFloat = 1.0
    source_loss_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.06
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.1


class Wilder:
    def __init__(self,n:int) -> None:
        self.seed=deque(maxlen=n)
        self.value=None

    def update(self,value:float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed)==self.seed.maxlen:
                self.value=sum(self.seed)/len(self.seed)
        else:
            self.value+=(value-self.value)/self.seed.maxlen
        return self.value


class Rsi:
    def __init__(self,period:int) -> None:
        self.gain,self.loss=Wilder(period),Wilder(period)
        self.previous=None

    def update(self,value:float) -> float | None:
        previous,self.previous=self.previous,value
        if previous is None:
            return None
        gain=self.gain.update(max(value-previous,0))
        loss=self.loss.update(max(previous-value,0))
        if gain is None or loss is None:
            return None
        return 100*gain/(gain+loss) if loss else 100.0
class Sma:
    def __init__(self, length: int) -> None:
        self.values = deque(maxlen=length)

    def update(self, value: float | None) -> float | None:
        if value is not None:
            self.values.append(value)
        if len(self.values) == self.values.maxlen:
            return sum(self.values) / len(self.values)
        return None


class Signal:
    def __init__(self,config) -> None:
        self.config=config
        if config.direction not in {"Both","Long Only","Short Only"} or config.mode not in {"Both","RSI Only","ROC Only"}:
            raise ValueError("Unsupported oscillator or direction mode")
        if config.trend_filter not in {"Above","Below","Don't Include"}:
            raise ValueError("Unsupported trend filter")
        if not config.rsi_lower < config.rsi_upper or not config.roc_lower <= 0 <= config.roc_upper:
            raise ValueError("Signal thresholds must preserve direction ordering.")
        self.rsi=Rsi(config.rsi_length)
        self.roc_length_rsi=Rsi(config.roc_length)
        self.closes=deque(maxlen=config.roc_length+1)
        self.long,self.short,self.trend=(Sma(n) for n in (config.long_length,config.short_length,config.trend_length))
        self.exit_sides=()
        self.side=0
        self.active=self.previous_protection=None

    def observe_position(self,side) -> None:
        self.side=side

    def update(self,bar,historical=False) -> int | None:
        c=self.config
        p=bar.close.as_double()
        rsi=self.rsi.update(p)
        other_rsi=self.roc_length_rsi.update(p)
        self.closes.append(p)
        first=self.closes[0]
        roc=100*(p/first-1) if len(self.closes)==self.closes.maxlen and first else None
        long,short,trend=(ma.update(p) for ma in (self.long,self.short,self.trend))
        self.exit_sides=()
        if historical:
            return None
        self.previous_protection,self.active=self.active,(
            self.side,p*c.source_loss_pct/100 if c.use_stop else None,p*c.source_take_pct/100 if c.use_profit else None,
        ) if self.side else None
        use_long=c.direction!="Short Only"
        use_short=c.direction!="Long Only"
        self.exit_sides=tuple(side for side,enabled in (
            (1,use_long and long is not None and p>long),(-1,use_short and short is not None and p<short)
        ) if enabled)
        if c.trend_filter!="Don't Include" and (trend is None or (
                c.trend_filter=="Above" and p<=trend or c.trend_filter=="Below" and p>=trend)):
            return None
        rsi_long=rsi is not None and rsi<c.rsi_lower
        rsi_short=rsi is not None and rsi>c.rsi_upper
        roc_long=roc is not None and roc<c.roc_lower
        roc_short=roc is not None and roc>c.roc_upper
        # 源在这一组合用 ROC 周期计算 RSI，再与 ROC 门限比较。
        if c.direction=="Both" and c.trend_filter=="Don't Include" and c.mode=="ROC Only":
            roc_long=other_rsi is not None and other_rsi<c.roc_lower
        long_ok=(c.mode=="ROC Only" or rsi_long) and (c.mode=="RSI Only" or roc_long)
        short_ok=(c.mode=="ROC Only" or rsi_short) and (c.mode=="RSI Only" or roc_short)
        if use_long and long_ok and long is not None and p<long:
            return 1
        if use_short and short_ok and short is not None and p>short:
            return -1
        return None

    def protection_hit(self,position,bar) -> bool:
        prior=self.previous_protection
        side=1 if position.is_long else -1
        if prior is None or prior[0]!=side:
            return False
        _,loss,take=prior
        high,low,entry=bar.high.as_double(),bar.low.as_double(),float(position.avg_px_open)
        if side>0:
            return (loss is not None and low<=entry-loss) or (take is not None and high>=entry+take)
        return (loss is not None and high>=entry+loss) or (take is not None and low<=entry-take)

    def save(self) -> dict[str,bytes]:
        return {"protection":json.dumps(self.active).encode()}

    def load(self,state:dict[str,bytes]) -> None:
        self.active=json.loads(state.get("protection",b"null"))


class RsiRocMeanReversion(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: RsiRocMeanReversionConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None or self.instrument.is_inverse:
            self.log.error(f"Linear instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _signal(self, bar: Bar, historical: bool = False) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar, historical=historical)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data, historical=True)

    def _positions(self):
        return self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)

    def _working(self):
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return [order for order in (*orders, *inflight) if not order.is_closed]

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if bar.ts_event <= self._last_bar_ns:
            return
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        self._signals.observe_position(side)
        target = self._signal(bar)
        if target in (None, side) and side in self._signals.exit_sides:
            target = 0
        if target != self._rejected_target:
            self._rejected_target = None
        # 反手指令只在产生它的这根 K 线有效。
        self._deferred_entry = None
        # 显式全平信号与止损都持续到空仓，以保护尚在撤单中的部分成交。
        if position is not None and (self._stop_hit(position, bar) or target == 0):
            self._exit_latched = True

        orders = self._working()
        if self._opening is not None and not self._opening.is_closed:
            orders.append(self._opening)
        if orders:
            # 开仓市价单跨过一根完整 K 线仍未终结时尝试撤单，确认前继续计入预留。
            opening_orders = {order.client_order_id: order for order in orders if not order.is_reduce_only}
            for order in opening_orders.values():
                if not order.is_pending_cancel and order.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(order.client_order_id)
                    self.cancel_order(order)
            # 即使撤单尚未确认，也立即保护已成交的实际仓位；仅减仓单不重复提交。
            if self._exit_latched and position is not None and not any(order.is_reduce_only for order in orders):
                self.close_position(position, reduce_only=True)
            return
        self._cancel_requested.clear()
        if self._exit_latched:
            if position is not None:
                self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
        if target is None or target == side:
            return
        if position is not None:
            if target:
                self._deferred_entry = (position.id, target, price)
            self.close_position(position, reduce_only=True)
        elif target:
            self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        if self._positions() or self._working() or self._exit_latched:
            return
        position_id, target, price = self._deferred_entry
        if event.position_id != position_id:
            return
        self._deferred_entry = None
        self._enter(target, price)

    def _stop_hit(self, position, bar: Bar) -> bool:
        # 保护按实际成交均价重建，进程重启后也可计算。
        if self._signals.protection_hit(position, bar):
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        pct = self.config.stop_loss_pct
        if position.is_long:
            return bar.low.as_double() * 100 <= entry * (100 - pct)
        return bar.high.as_double() * 100 >= entry * (100 + pct)

    def _enter(self, target: int, price: float) -> None:
        if self._rejected_target == target:
            return
        quantity = self._qty(price)
        if quantity is None:
            self._rejected_target = target
            return
        self._opening_target = target
        self._opening = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(self._opening)

    def on_order_denied(self, event) -> None:
        if self._opening is not None and event.client_order_id == self._opening.client_order_id:
            self._rejected_target = self._opening_target

    def on_order_rejected(self, event) -> None:
        self.on_order_denied(event)

    def _qty(self, price: float):
        # 风控使用账户当前权益、实际持仓和未终结开仓订单的预留。
        instrument = self.instrument
        assert instrument is not None
        c = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [c.instrument_id], fallback_price=price,
            )
            multiplier = float(instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(c.instrument_id), error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(c.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals = Signal(self.config)
        self._last_bar_ns = -1
        self._deferred_entry: tuple[PositionId, int, float] | None = None
        self._opening = None
        self._opening_target: int | None = None
        self._rejected_target: int | None = None
        self._cancel_requested = set()
        self._exit_latched = False

    def on_save(self) -> dict[str, bytes]:
        return self._signals.save()

    def on_load(self, state: dict[str, bytes]) -> None:
        self._signals.load(state)
