from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "vortex-indicator-band-strategy"


class VortexIndicatorBandStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vortex_period: PositiveInt = 15
    vortex_smooth: PositiveInt = 10
    band_range: PositiveInt = 35
    band_smooth: PositiveInt = 19
    source_loss_pct: PositiveFloat = 0.15
    dma_fast: PositiveInt = 10
    dma_slow: PositiveInt = 50
    dma_multiplier: PositiveInt = 10
    displacement: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.06
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.1


class T3:
    """按六级 EMA 的 3 至 6 级加权，使用源固定 0.7 系数。"""

    COEFFICIENTS=(4.913,-6.069,2.499,-0.343)

    def __init__(self, period: int) -> None:
        self.weight=2/(period+1)
        self.levels=None

    def update(self, value: float) -> float:
        if self.levels is None:
            self.levels=[value]*6
        else:
            for i,old in enumerate(self.levels):
                value=old+self.weight*(value-old)
                self.levels[i]=value
        return sum(c*v for c,v in zip(self.COEFFICIENTS,self.levels[2:],strict=True))


class Signal:
    """平滑 Vortex 触发，并按实际仓位毛盈亏跟踪退出。"""

    def __init__(self, config: VortexIndicatorBandStrategyConfig) -> None:
        c=self.config=config
        self.vortex=deque(maxlen=c.vortex_period)
        self.vip=T3(c.vortex_smooth)
        self.vim=T3(c.vortex_smooth)
        self.ranges=deque(maxlen=c.band_range)
        self.band=T3(c.band_smooth)
        self.dma_fast=T3(max(1,(c.dma_multiplier*c.dma_fast*8+5)//10))
        self.dma_mid=T3(c.dma_multiplier*c.dma_fast)
        self.dma_slow=T3(c.dma_multiplier*c.dma_slow)
        self.dma_history=deque(maxlen=c.displacement+1)
        self.trend_fast=T3(50)
        self.trend_slow=T3(200)
        self.previous=None
        self.cross_data=None
        self.max_profit=0.0
        self.stopped=False

    def update(self, bar: Bar) -> int | None:
        c=self.config
        hi,lo,close=(v.as_double() for v in (bar.high,bar.low,bar.close))
        previous,self.previous=self.previous,(hi,lo,close)
        slow=self.dma_slow.update(close)
        current=self.dma_fast.update(close)-slow
        self.dma_history.append(self.dma_mid.update(close)-slow)
        trend_fast,trend_slow=self.trend_fast.update(close),self.trend_slow.update(close)
        if previous is None:
            return None
        ph,pl,pc=previous
        self.vortex.append((abs(hi-pl),abs(lo-ph),max(hi-lo,abs(hi-pc),abs(lo-pc))))
        if len(self.vortex)<self.vortex.maxlen:
            return None
        positive,negative,tr=(sum(col) for col in zip(*self.vortex,strict=True))
        if tr<=0:
            return None
        vip,vim=self.vip.update(positive/tr),self.vim.update(negative/tr)
        self.ranges.append((abs(vip),abs(vim)))
        high_band=self.band.update((max(x for x,_ in self.ranges)+max(y for _,y in self.ranges))/2)
        low_band=2-high_band
        now=(vip-low_band,vip-vim,vim-high_band)
        prior,self.cross_data=self.cross_data,now
        if prior is None or len(self.dma_history)<self.dma_history.maxlen:
            return None
        lagged=self.dma_history[0]
        long=(prior[0]<=0<now[0] or prior[1]<=0<now[1])
        short=(prior[2]>=0>now[2] or prior[1]>=0>now[1])
        if long and current>lagged and trend_fast>trend_slow and close>trend_fast:
            return 1
        if short and current<lagged and trend_fast<trend_slow and close<trend_fast:
            return -1
        return None

    def position_exit(self, bar: Bar, position, side: int, multiplier: float) -> bool:
        units=float(position.quantity)*multiplier if position is not None else 0
        if units<1:
            self.max_profit=0.0
            self.stopped=False
            return False
        avg=float(position.avg_px_open)
        profit=side*(bar.close.as_double()-avg)*units
        threshold=avg*self.config.source_loss_pct/100
        # 源先比较是否超过启动利润，回吐比较仅在启动阈值之上进行。
        if profit>threshold:
            if profit>self.max_profit:
                self.max_profit=profit
            elif profit<0.70*self.max_profit:
                self.stopped=True
        elif profit < -threshold:
            self.stopped=True
        return self.stopped


class VortexIndicatorBandStrategy(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: VortexIndicatorBandStrategyConfig) -> None:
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
        target = self._signal(bar)
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        exit_position = self._signals.position_exit(bar, position, side, float(self.instrument.multiplier))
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
