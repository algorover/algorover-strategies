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

STRATEGY_SLUG = "divergent-trader-v2-ath-52w-mechanical-breakout"


class HistoricalHighBreakoutConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_local_high: bool
    use_weekly_high: bool
    local_window: PositiveInt
    atr_length: PositiveInt
    atr_multiplier: float
    use_ema_exit: bool
    ema_length: PositiveInt
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2 / (length + 1)
        self.value: float | None = None

    def update(self, sample: float) -> float:
        """以第一个有效输入初始化，随后递推指数平均。"""
        if self.value is None:
            self.value = sample
        else:
            self.value += self.alpha * (sample - self.value)
        return self.value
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

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None



_DAY_NS=86_400_000_000_000


class WeeklyHigh:
    """只锁定完整 UTC 周。周末收盘的结果从下一日开始使用。"""

    def __init__(self) -> None:
        self._last_close: int | None=None
        self._count=0
        self._high=0.
        self._weeks: deque[float]=deque(maxlen=52)
        self.level: float | None=None

    def update(self, high: float, close_ns: int) -> float | None:
        if self._last_close is not None and close_ns-self._last_close!=_DAY_NS:
            self._count=0
            self._weeks.clear()
            self.level=None
        self._last_close=close_ns
        prior=self.level
        weekday=(close_ns//_DAY_NS+2)%7
        if weekday==0:
            self._count=1
            self._high=high
        elif self._count:
            self._count+=1
            self._high=max(self._high,high)
        if weekday==6:
            if self._count==7:
                self._weeks.append(self._high)
                self.level=max(self._weeks)
            self._count=0
        return prior


class HighBreakoutSignal:
    """比较上一根之前的本图极值和上一完整周投影。"""

    def __init__(self, config: HistoricalHighBreakoutConfig) -> None:
        self.cfg=config
        self._highs: deque[float]=deque(maxlen=config.local_window)
        self._weekly=WeeklyHigh()
        self._atr=WilderAtr(config.atr_length)
        self._ema=Ema(config.ema_length)

    def update(self,price:float,high:float,low:float,close_ns:int) -> tuple[bool,float | None,float]:
        local=max(self._highs) if self._highs else None
        self._highs.append(high)
        weekly=self._weekly.update(high,close_ns)
        self._atr.update(high,low,price)
        buy=(self.cfg.use_local_high and local is not None and high>local) or (
            self.cfg.use_weekly_high and weekly is not None and high>weekly
        )
        return buy,self._atr.value,self._ema.update(price)


class HistoricalHighBreakout(Strategy):
    def __init__(self, config: HistoricalHighBreakoutConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.bar_type.spec.timedelta.value!=_DAY_NS:
            raise ValueError("This strategy requires daily bars")
        if not isfinite(config.atr_multiplier) or config.atr_multiplier<=0:
            raise ValueError("ATR multiplier must be positive and finite")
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
        enter, atr, ema = self._signal.update(price,float(bar.high),float(bar.low),bar.ts_event)
        if not allow_orders or self.instrument is None:
            return
        filters={"instrument_id":self.config.instrument_id,"strategy_id":self.id}
        positions=self.cache.positions_open(**filters)
        working=self.cache.orders_open(**filters)
        inflight=self.cache.orders_inflight(**filters)
        entries=[o for o in working if not o.is_reduce_only]
        stops=[o for o in working if o.is_reduce_only and "source-exit" in (getattr(o,"tags",None) or ())]
        position=positions[0] if positions else None
        trigger=None
        if position is None:
            self._peak=None
        else:
            high=float(bar.high)
            self._peak=high if self._peak is None else max(self._peak,high)
            risk=price<=float(position.avg_px_open)*(1-self.config.stop_loss_pct/100)
            if risk or (self.config.use_ema_exit and price<ema):
                self._exit_latched=True
            if not self.config.use_ema_exit and atr is not None:
                trigger=self.instrument.make_price(self._peak-atr*self.config.atr_multiplier)
                # 跨过新触发价时已进入市价阶段，终结旧单后按实际仓位退出。
                if float(trigger)>=price or float(trigger)<=0:
                    self._exit_latched=True

        self._desired_trigger=trigger
        if self._exit_latched:
            for order in (*entries,*stops):
                self._request_cancel(order)
            if working or inflight:
                return
            if position is not None:
                if not self._close_requested:
                    self._close_requested=True
                    self.close_position(position,reduce_only=True)
                return
            self._exit_latched=self._close_requested=False
            self._cancel_requested.clear()
            return

        if position is None:
            if stops:
                for order in stops:
                    self._request_cancel(order)
                return
            if enter and not working and not inflight:
                self._submit_entry(price)
            return
        if self.config.use_ema_exit:
            for order in stops:
                self._request_cancel(order)
            return
        if trigger is None:
            return
        if stops:
            for order in stops:
                if order.trigger_price!=trigger or order.leaves_qty!=position.quantity:
                    self._request_cancel(order)
            return
        if any(order.is_reduce_only for order in (*working,*inflight)):
            return
        self._submit_source_stop(position,trigger)

    def _submit_source_stop(self, position, trigger) -> None:
        self.submit_order(self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,order_side=OrderSide.SELL,
            quantity=position.quantity,trigger_price=trigger,reduce_only=True,tags=["source-exit"],
        ))

    def _request_cancel(self, order) -> None:
        # 停止单撤单确认前不重挂，避免重复减少当前仓位。
        if order.client_order_id not in self._cancel_requested:
            self._cancel_requested.add(order.client_order_id)
            self.cancel_order(order)

    def on_order_canceled(self,event) -> None:
        if event.instrument_id!=self.config.instrument_id:
            return
        self._cancel_requested.discard(event.client_order_id)
        filters={"instrument_id":self.config.instrument_id,"strategy_id":self.id}
        positions=self.cache.positions_open(**filters)
        if not positions:
            return
        working=self.cache.orders_open(**filters)
        inflight=self.cache.orders_inflight(**filters)
        if self._exit_latched:
            if not working and not inflight and not self._close_requested:
                self._close_requested=True
                self.close_position(positions[0],reduce_only=True)
            return
        # 不必等下一根日线。撤单终结即可按最新已知价格和实仓量恢复保护。
        if self._desired_trigger is not None and not any(o.is_reduce_only for o in (*working,*inflight)):
            self._submit_source_stop(positions[0],self._desired_trigger)

    def on_order_cancel_rejected(self,event) -> None:
        if event.instrument_id==self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def on_order_rejected(self,event) -> None:
        if event.instrument_id!=self.config.instrument_id:
            return
        order=self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only:
            self._exit_latched=True
            self._close_requested=False

    def on_order_denied(self,event) -> None:
        self.on_order_rejected(event)

    def on_save(self) -> dict[str,bytes]:
        """保存最高价锚点，重启后继续管理存量仓位。"""
        return {"peak":repr(self._peak).encode("ascii")} if self._peak is not None else {}

    def on_load(self,state: dict[str,bytes]) -> None:
        if "peak" in state:
            peak=float(state["peak"])
            if not isfinite(peak) or peak<=0:
                raise ValueError("Invalid saved high")
            self._peak=peak

    def _submit_entry(self, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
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
        self._signal = HighBreakoutSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._peak: float | None=None
        self._desired_trigger=None
