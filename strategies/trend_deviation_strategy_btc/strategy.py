from __future__ import annotations

from collections import deque
from statistics import pstdev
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


STRATEGY_SLUG = "trend-deviation-strategy-btc"


class DirectionalConfluenceReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    di_length: PositiveInt = 15
    band_length: PositiveInt = 13
    band_multiple: PositiveFloat = 2.3
    stc_length: PositiveInt = 14
    stc_fast: PositiveInt = 25
    stc_slow: PositiveInt = 60
    stc_multiple: PositiveFloat = 1.5
    macd_fast: PositiveInt = 15
    macd_slow: PositiveInt = 200
    macd_signal: PositiveInt = 25
    momentum_length: PositiveInt = 10
    aroon_length: PositiveInt = 5
    trend_length: PositiveInt = 200
    trend_factor: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 1000
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1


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


class Atr:
    def __init__(self, n: int) -> None:
        self.average = Wilder(n)
        self.close = None

    def update(self, bar) -> float | None:
        high, low, close = (v.as_double() for v in (bar.high, bar.low, bar.close))
        previous, self.close = self.close, close
        tr = high - low if previous is None else max(high - low, abs(high - previous), abs(low - previous))
        return self.average.update(tr)


class Dmi:
    def __init__(self, di_length: int, adx_length: int) -> None:
        self.up = Wilder(di_length)
        self.down = Wilder(di_length)
        self.range = Wilder(di_length)
        self.adx = Wilder(adx_length)
        self.previous = None

    def update(self, bar):
        high, low, close = (v.as_double() for v in (bar.high, bar.low, bar.close))
        previous, self.previous = self.previous, (high, low, close)
        if previous is None:
            return None, None, None
        up, down = high - previous[0], previous[1] - low
        plus = self.up.update(up if up > max(down, 0) else 0)
        minus = self.down.update(down if down > max(up, 0) else 0)
        tr = self.range.update(max(high - low, abs(high - previous[2]), abs(low - previous[2])))
        if not tr or plus is None or minus is None:
            return None, None, None
        plus, minus = 100 * plus / tr, 100 * minus / tr
        dx = 100 * abs(plus - minus) / (plus + minus) if plus + minus else 0
        return plus, minus, self.adx.update(dx)


class Trend:
    def __init__(self,length,multiple) -> None:
        self.atr=Atr(length)
        self.multiple=multiple
        self.upper=self.lower=self.previous_close=None
        self.side=-1

    def update(self,bar) -> int:
        atr=self.atr.update(bar)
        if atr is None:
            return 0
        h,l,p=(v.as_double() for v in (bar.high,bar.low,bar.close))
        middle=(h+l)/2
        high,low=middle+self.multiple*atr,middle-self.multiple*atr
        old=self.side
        if self.upper is not None:
            if high>self.upper and self.previous_close<=self.upper:
                high=self.upper
            if low<self.lower and self.previous_close>=self.lower:
                low=self.lower
            if old<0 and p>high:
                self.side=1
            if old>0 and p<low:
                self.side=-1
        self.upper,self.lower,self.previous_close=high,low,p
        return self.side if self.side!=old else 0


class Stc:
    def __init__(self,config) -> None:
        self.fast,self.slow=Ema(config.stc_fast),Ema(config.stc_slow)
        self.windows=(deque(maxlen=config.stc_length),deque(maxlen=config.stc_length))
        self.raw=[0.0,0.0]
        self.smooth=[None,None]
        self.multiple=config.stc_multiple

    def update(self,p) -> float:
        value=self.fast.update(p)-self.slow.update(p)
        for i,window in enumerate(self.windows):
            window.append(value)
            span=max(window)-min(window)
            if span>0:
                self.raw[i]=100*(value-min(window))/span
            prior=self.smooth[i]
            self.smooth[i]=self.raw[i] if prior is None else prior+self.multiple*(self.raw[i]-prior)
            value=self.smooth[i]
        return value


class Signal:
    def __init__(self,config) -> None:
        self.config=config
        self.dmi=Dmi(config.di_length,34)
        self.stc=Stc(config)
        self.trend=Trend(config.trend_length,config.trend_factor)
        self.macd=(Ema(config.macd_fast),Ema(config.macd_slow),Ema(config.macd_signal))
        self.ranges=deque(maxlen=config.aroon_length+1)
        self.bands=deque(maxlen=config.band_length)
        self.closes=deque(maxlen=config.momentum_length+1)
        self.stc_values=deque(maxlen=4)
        self.previous_dmi=self.previous_momentum=self.previous_aroon=None

    def update(self,bar) -> int | None:
        c=self.config
        h,l,p=(v.as_double() for v in (bar.high,bar.low,bar.close))
        src=(h+l+p)/3
        plus,minus,_=self.dmi.update(bar)
        dmi=plus-minus if plus is not None and minus is not None else None
        previous_dmi,self.previous_dmi=self.previous_dmi,dmi
        self.bands.append(src)
        self.closes.append(p)
        self.ranges.append((h,l))
        self.stc_values.append(self.stc.update(p))
        trend=self.trend.update(bar)
        fast,slow,signal=self.macd
        macd=fast.update(p)-slow.update(p)
        hist=macd-signal.update(macd)
        momentum=p-self.closes[0] if len(self.closes)==self.closes.maxlen else None
        old_momentum,self.previous_momentum=self.previous_momentum,momentum
        # 相等极值用最近根，Aroon 两方向源比较刻意不互换。
        high_index=max(range(len(self.ranges)),key=lambda i:(self.ranges[i][0],i))
        low_index=min(range(len(self.ranges)),key=lambda i:(self.ranges[i][1],-i))
        aroon=high_index-low_index
        old_aroon,self.previous_aroon=self.previous_aroon,aroon
        if previous_dmi is None or dmi is None or len(self.bands)<self.bands.maxlen:
            return None
        center=sum(self.bands)/len(self.bands)
        deviation=c.band_multiple*pstdev(self.bands)
        stc=self.stc_values[-1]
        if len(self.stc_values)==4:
            a,b,d,_=self.stc_values
            stc_long=a>=b<=d and stc<60
            stc_short=a<=b>=d and stc>40
        else:
            stc_long=stc_short=False
        long_mom=momentum is not None and old_momentum is not None and momentum>max(0,old_momentum)
        short_mom=momentum is not None and old_momentum is not None and momentum<min(0,old_momentum)
        if previous_dmi<=0<dmi and src<center+deviation and (
                long_mom or hist>0 or trend==1 or stc_long or stc<25
                or aroon<0 or old_aroon is not None and old_aroon<=0<aroon):
            return 1
        if previous_dmi>=0>dmi and src>center-deviation and (
                short_mom or hist<0 or trend==-1 or stc_short or stc>75
                or aroon>0 or old_aroon is not None and old_aroon>=0>aroon):
            return -1
        return None


class DirectionalConfluenceReversal(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: DirectionalConfluenceReversalConfig) -> None:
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
