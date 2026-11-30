from __future__ import annotations

import json
from collections import deque
from statistics import pstdev
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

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
from nautilus_trader.model.instruments import Equity, Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stochastic-dynamic-volatility-band-model"


class StockBandReturnWithSignalExpiryConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 5
    multiplier: PositiveFloat = 1.67
    exit_bars: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.1


_NEW_YORK = ZoneInfo("America/New_York")
_DAY_NS = 86_400_000_000_000
# 仅用于预热请求。覆盖参考标的上市后已知的额外休市，不声称包含未来临时休市。
_EXTRA_NYSE_CLOSURES = frozenset({
    date(1994, 4, 27), date(2001, 9, 11), date(2001, 9, 12), date(2001, 9, 13),
    date(2001, 9, 14), date(2004, 6, 11), date(2007, 1, 2), date(2012, 10, 29),
    date(2012, 10, 30), date(2018, 12, 5), date(2025, 1, 9),
})


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday-first.weekday()) % 7 + 7*(nth-1))


@lru_cache(maxsize=16)
def _nyse_holidays(year: int) -> frozenset[date]:
    """NYSE 常规整日假期；不用于新增交易日期过滤。"""
    def observed(day: date) -> date:
        return day-timedelta(days=1) if day.weekday()==5 else day+timedelta(days=1) if day.weekday()==6 else day

    # 公历复活节算法，向前两日取得 Good Friday。
    a=year % 19
    b,c=divmod(year,100)
    d,e=divmod(b,4)
    f=(b+8)//25
    g=(b-f+1)//3
    h=(19*a+b-d-g+15) % 30
    i,k=divmod(c,4)
    l=(32+2*e+2*i-h-k) % 7
    m=(a+11*h+22*l)//451
    month,day=divmod(h+l-7*m+114,31)
    good_friday=date(year,month,day+1)-timedelta(days=2)
    memorial=date(year,5,31)
    holidays={_nth_weekday(year,2,0,3), good_friday,
              memorial-timedelta(days=memorial.weekday()), observed(date(year,7,4)),
              _nth_weekday(year,9,0,1), _nth_weekday(year,11,3,4), observed(date(year,12,25))}
    # NYSE 不为周六元旦在前一年周五补休。
    if date(year,1,1).weekday()!=5:
        holidays.add(observed(date(year,1,1)))
    if year>=1998:
        holidays.add(_nth_weekday(year,1,0,3))
    if year>=2022:
        holidays.add(observed(date(year,6,19)))
    return frozenset(holidays)


def history_request_start(config: StockBandReturnWithSignalExpiryConfig, now: datetime, *, equity_sessions: bool) -> datetime:
    """保留 warmup_days 下限，并请求足够历史形成窗口及前根状态。"""
    lower_bound=now-timedelta(days=config.warmup_days)
    bar_ns=int(config.bar_type.spec.timedelta.value)
    if not equity_sessions or bar_ns!=_DAY_NS:
        # 非股票日线按实际周期多留一根；不在本策略复制一般时段/聚合框架。
        return min(lower_bound,now-timedelta(seconds=bar_ns*(config.length+1)/1_000_000_000))
    remaining=config.length+2  # 请求端点和少量临时缺失余量，不是任意缺口的完整性保证。
    day=now.astimezone(_NEW_YORK).date()
    while remaining:
        day-=timedelta(days=1)
        if day.weekday()<5 and day not in _nyse_holidays(day.year) and day not in _EXTRA_NYSE_CLOSURES:
            remaining-=1
    calendar_start=datetime.combine(day,time.min,tzinfo=_NEW_YORK).astimezone(timezone.utc)
    return min(lower_bound,calendar_start)


class Signal:
    def __init__(self,c) -> None:
        if c.length<2 or c.multiplier>(c.length-1)**.5:
            raise ValueError("Unsafe combination of band length and width")
        self.config=c
        self.prices=deque(maxlen=c.length)
        self.previous=None
        self.ages={1:None,-1:None}
        self.exit_sides=()

    def update(self,bar,historical=False) -> int | None:
        p=bar.close.as_double()
        self.prices.append(p)
        self.exit_sides=()
        if len(self.prices)<self.prices.maxlen:
            return None
        mean=sum(self.prices)/len(self.prices)
        offset=self.config.multiplier*pstdev(self.prices)
        lower,upper=p-mean+offset,p-mean-offset
        previous,self.previous=self.previous,(lower,upper)
        if previous is None or historical:
            return None
        target=1 if previous[0]<=0<lower else -1 if previous[1]>=0>upper else None
        # 退出按最近同向信号计龄，不以实际成交时间或仓位开立时间计龄。
        for side,age in self.ages.items():
            self.ages[side]=0 if target==side else age+1 if age is not None else None
        self.exit_sides=tuple(side for side,age in self.ages.items() if age is not None and age>=self.config.exit_bars)
        return target

    def source_notional(self,equity,price,multiplier) -> float:
        return price*multiplier

    def save(self) -> dict[str,bytes]:
        return {"ages":json.dumps(self.ages).encode()}

    def load(self,state:dict[str,bytes]) -> None:
        self.ages={int(side):age for side,age in json.loads(state.get("ages",b'{"1":null,"-1":null}')).items()}


class StockBandReturnWithSignalExpiry(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: StockBandReturnWithSignalExpiryConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=history_request_start(self.config,self.clock.utc_now(),equity_sessions=isinstance(self.instrument,Equity)),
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
        target = self._signal(bar)
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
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
            sizing_base = snapshot.current_equity * c.leverage * c.order_fraction
            size_multiplier = self._signals.source_notional(snapshot.current_equity, price, multiplier) / sizing_base if sizing_base > 0 else 1.0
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
                strategy_size_multiplier=size_multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(int(raw) if c.instrument_id.venue.value == "ALPACA" else raw, round_down=True),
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
