from __future__ import annotations

from collections import deque
from statistics import pstdev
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


STRATEGY_SLUG = "z-regime-switch-adaptive-z-score-reversion-and"


class ZScoreRegimeWithTimeStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    z_period: PositiveInt = 60
    velocity_period: PositiveInt = 3
    atr_period: PositiveInt = 14
    regime_period: PositiveInt = 120
    hot: float = 0.5
    use_er: bool = True
    er_period: PositiveInt = 20
    rev_er: float = 0.35
    trend_er: float = 0.4
    use_bias: bool = True
    bias_period: PositiveInt = 200
    rev_entry: PositiveFloat = 2.0
    rev_exit: float = 0.25
    trend_entry: PositiveFloat = 1.5
    trend_exit: float = 0.25
    stop_mult: PositiveFloat = 2.5
    max_bars: PositiveInt = 30
    allow_long: bool = True
    allow_short: bool = True
    use_reversion: bool = True
    use_trend: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.9
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.99


class Ema:
    def __init__(self,n:int) -> None:
        self.alpha=2/(n+1)
        self.value=None

    def update(self,value:float) -> float:
        self.value=value if self.value is None else self.value+self.alpha*(value-self.value)
        return self.value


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





class Signal:
    def __init__(self,config) -> None:
        c=self.config=config
        self.prices=deque(maxlen=c.z_period)
        self.regime=deque(maxlen=c.regime_period)
        self.efficiency=deque(maxlen=c.er_period+1)
        self.atr=Wilder(c.atr_period)
        self.velocity=Ema(c.velocity_period)
        self.bias=Ema(c.bias_period)
        self.side=0
        self.z=self.previous_z=None
        self.index=0
        self.mode=self.entry_atr=self.entry_index=None
        self.active_id=self.stop=None
        self.restored=None
        self.seen_live=False

    def observe_position(self,side:int) -> None:
        self.side=side
        if side and not self.seen_live and self.restored is None:
            # 历史回补生成的候选不得为已存在的实仓补写信号状态。
            self.mode=self.entry_atr=self.entry_index=None
        self.seen_live=True
        if self.restored is not None:
            if side:
                self.mode,self.entry_atr,elapsed,self.active_id,self.stop=self.restored
                self.entry_index=self.index-elapsed
            self.restored=None

    @staticmethod
    def zscore(window) -> float | None:
        if len(window)<window.maxlen:
            return None
        deviation=pstdev(window)
        return (window[-1]-sum(window)/len(window))/deviation if deviation else None

    def update(self,bar) -> int | None:
        c=self.config
        h,l,p=(v.as_double() for v in (bar.high,bar.low,bar.close))
        self.index+=1
        tr=h-l if not self.prices else max(h-l,abs(h-self.prices[-1]),abs(l-self.prices[-1]))
        atr=self.atr.update(tr)
        average=self.bias.update(p)
        self.prices.append(p)
        self.efficiency.append(p)
        if atr is not None and p>0:
            self.regime.append(atr/p*100)
        old,self.z=self.z,self.zscore(self.prices)
        self.previous_z=old
        regime=self.zscore(self.regime)
        if old is None or self.z is None:
            return None
        velocity=self.velocity.update(self.z-old)
        if self.side or regime is None or len(self.efficiency)<self.efficiency.maxlen:
            return None
        series=list(self.efficiency)
        path=sum(abs(a-b) for a,b in zip(series,series[1:]))
        if path<=0:
            return None
        efficiency=abs(series[-1]-series[0])/path
        hot=regime>c.hot
        for side,allowed in ((1,c.allow_long),(-1,c.allow_short)):
            if not allowed or c.use_bias and side*(p-average)<=0 or side*velocity<=0:
                continue
            prior,current=side*old,side*self.z
            reversion=c.use_reversion and not hot and (not c.use_er or efficiency<=c.rev_er) and prior<=-c.rev_entry<current
            trend=c.use_trend and hot and (not c.use_er or efficiency>=c.trend_er) and prior<=c.trend_entry<current
            if reversion or trend:
                self.mode,self.entry_atr,self.entry_index=(1 if reversion else 2),atr,self.index
                return side
        return None

    def position_exit(self,bar,position,side:int) -> bool:
        if position is None or self.entry_index is None:
            return False
        if self.index-self.entry_index>=self.config.max_bars:
            return True
        if self.z is None:
            return False
        if self.mode==1:
            return side*self.z>=-self.config.rev_exit
        return self.previous_z is not None and side*self.previous_z>=self.config.trend_exit>side*self.z

    def protection_hit(self,position,bar) -> bool:
        prior=self.stop if self.active_id==str(position.id) else None
        self.active_id=str(position.id)
        side=1 if position.is_long else -1
        self.stop=None if self.entry_atr is None else float(position.avg_px_open)-side*self.config.stop_mult*self.entry_atr
        probe=bar.low.as_double() if side>0 else bar.high.as_double()
        return prior is not None and side*(probe-prior)<=0

    def save(self) -> dict[str,bytes]:
        if self.entry_index is None or self.side==0:
            return {}
        return {"mode_risk_state":json.dumps([self.mode,self.entry_atr,self.index-self.entry_index,self.active_id,self.stop]).encode()}

    def load(self,state:dict[str,bytes]) -> None:
        if "mode_risk_state" in state:
            self.restored=json.loads(state["mode_risk_state"])


class ZScoreRegimeWithTimeStop(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: ZScoreRegimeWithTimeStopConfig) -> None:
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

    def _signal(self, bar: Bar) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data)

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
        exit_position = self._signals.position_exit(bar, position, side)
        if target in (None, side) and exit_position:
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
