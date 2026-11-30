# 原逻辑作者 SoftKill。
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "crypto-bot-lower-timeframes"


class CryptoBotLowerTimeframesConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 50
    ema_slow_period: PositiveInt = 100
    cross_source: str = 'close'
    ema_fast_source: str = 'close'
    ema_slow_source: str = 'close'
    stoch_period: PositiveInt = 5
    oversold: float = 20.0
    overbought: float = 80.0
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    macd_source: str = 'close'
    macd_oscillator_sma: bool = False
    macd_signal_sma: bool = False
    take_ratio: PositiveFloat = 0.1
    loss_ratio: PositiveFloat = 0.1
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.06
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.1


@dataclass(frozen=True)
class Snapshot:
    """K 线输入及其同根 EMA，用于延迟序列的交叉比较。"""

    source: float
    high: float
    low: float
    ema: float


class Average:
    """SMA 等齐窗口，EMA 从首个有效输入开始。"""

    def __init__(self, period: int, simple: bool) -> None:
        self.values = deque(maxlen=period)
        self.simple = simple
        self.value = None

    def update(self, value: float) -> float | None:
        if self.simple:
            self.values.append(value)
            return sum(self.values) / len(self.values) if len(self.values) == self.values.maxlen else None
        self.value = value if self.value is None else self.value + 2 * (value - self.value) / (self.values.maxlen + 1)
        return self.value


def cross(a: float, b: float, previous_a: float, previous_b: float) -> bool:
    return a > b and previous_a <= previous_b or a < b and previous_a >= previous_b


class Signal:
    """历史 K 线穿越负责触发保护挂出，旧保护跨后续 K 线持续。"""

    def __init__(self, config: CryptoBotLowerTimeframesConfig) -> None:
        self.config = config
        sources = {"close","open","high","low","hl2","hlc3","ohlc4"}
        if not all(src in sources for src in (config.cross_source,config.ema_fast_source,config.ema_slow_source,config.macd_source)):
            raise ValueError("Unsupported price source")
        self.fast = Average(config.ema_fast_period,False)
        self.slow = Average(config.ema_slow_period,False)
        self.macd_fast = Average(config.macd_fast_period,config.macd_oscillator_sma)
        self.macd_slow = Average(config.macd_slow_period,config.macd_oscillator_sma)
        self.macd_signal = Average(config.macd_signal_period,config.macd_signal_sma)
        self.bars = deque(maxlen=6)
        self.stoch = deque(maxlen=config.stoch_period)
        self.k_smooth = deque(maxlen=3)
        self.last_k = None
        self.touched = False
        self.touch_entry = {}
        self.last_touch = self.prior_touch = None
        self.position_key = None
        self.distances = None

    def update(self, bar: Bar) -> int | None:
        c = self.config
        op,hi,lo,close=(v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
        values = {"close":close,"open":op,"high":hi,"low":lo,"hl2":(hi+lo)/2,
                  "hlc3":(hi+lo+close)/3,"ohlc4":(op+hi+lo+close)/4}
        fast,slow=self.fast.update(values[c.ema_fast_source]),self.slow.update(values[c.ema_slow_source])
        macd_fast=self.macd_fast.update(values[c.macd_source])
        macd_slow=self.macd_slow.update(values[c.macd_source])
        macd=None if macd_fast is None or macd_slow is None else macd_fast-macd_slow
        signal=None if macd is None else self.macd_signal.update(macd)
        src=values[c.cross_source]
        self.bars.append(Snapshot(src,hi,lo,fast))
        self.stoch.append((hi,lo))
        if len(self.stoch)==self.stoch.maxlen:
            top,bottom=max(h for h,_ in self.stoch),min(l for _,l in self.stoch)
            if top>bottom:
                self.k_smooth.append(100*(close-bottom)/(top-bottom))
        k=sum(self.k_smooth)/3 if len(self.k_smooth)==3 else None
        previous_k,self.last_k=self.last_k,k
        source_cross=False
        self.touched=False
        if len(self.bars)>1:
            prior=self.bars[-2].ema
            for lag in range(min(5,len(self.bars)-1)):
                current,previous=self.bars[-1-lag],self.bars[-2-lag]
                # 原向上或向下的合并条件等价于这五个偏移任意方向交叉。
                source_cross |= cross(current.source,fast,previous.source,prior)
                if lag:
                    self.touched |= cross(current.low,fast,previous.low,prior) or cross(current.high,fast,previous.high,prior)
        self.prior_touch = self.last_touch
        if self.touched:
            self.last_touch = bar.ts_event,self._distances(close)
        if k is None or previous_k is None or signal is None or not (source_cross or self.touched):
            return None
        target=None
        if src>=fast and close>fast>slow and previous_k<=c.oversold<k and macd>=signal:
            target=1
        if src<=fast and close<fast<slow and previous_k>=c.overbought>k and macd<=signal:
            target=-1
        if target and self.touched:
            self.touch_entry[target]=bar.ts_event,self._distances(close)
        return target

    def _distances(self, signal_close: float) -> tuple[float,float]:
        # 源以 close×ratio÷tick 转成跳数，应用时再乘 tick，保留原报价量纲。
        return signal_close*self.config.take_ratio,signal_close*self.config.loss_ratio

    def protection_hit(self, position, bar: Bar) -> bool:
        side=1 if position.is_long else -1
        key=(position.id,position.ts_opened)
        if key!=self.position_key:
            self.position_key,self.distances=key,None
            if self.prior_touch is not None and self.prior_touch[0] >= position.ts_opened:
                self.distances=self.prior_touch[1]
            candidate=self.touch_entry.get(side)
            if self.distances is None and candidate is not None:
                at,distances=candidate
                interval=int(bar.bar_type.spec.timedelta.value)
                if at < bar.ts_event and at <= position.ts_opened <= at+interval:
                    self.distances=distances
        result=False
        if self.distances is not None:
            profit,loss=self.distances
            actual=float(position.avg_px_open)
            stop,take=actual-side*loss,actual+side*profit
            lo,hi=bar.low.as_double(),bar.high.as_double()
            result=(lo<=stop or hi>=take) if side==1 else (hi>=stop or lo<=take)
        if self.touched:
            self.distances=self._distances(bar.close.as_double())
        return result


class CryptoBotLowerTimeframes(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: CryptoBotLowerTimeframesConfig) -> None:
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
