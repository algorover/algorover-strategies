from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import exp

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

STRATEGY_SLUG = "supertrend-elite-trend-system"


class EliteVotingTrendConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt
    atr_factor: float
    alma_length: PositiveInt
    alma_offset: float
    alma_sigma: float
    cti_length: PositiveInt
    cti_threshold: float
    stc_fast: PositiveInt
    stc_slow: PositiveInt
    gunxo_first: PositiveInt
    gunxo_second: PositiveInt
    dema_length: PositiveInt
    dmi_length: PositiveInt
    mm_length: PositiveInt
    mm_threshold: PositiveInt
    dmi_loop_length: PositiveInt
    dmi_loop_ema: PositiveInt
    dmi_upper: float
    dmi_lower: float
    trend_oscillator_length: PositiveInt
    stoch_length: PositiveInt
    stoch_threshold: PositiveInt
    stoch_lower: float
    stoch_neutral: float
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
class SupertrendLine:
    """跟踪 Wilder ATR 和前根最终上下带。"""

    def __init__(self, config: EliteVotingTrendConfig) -> None:
        self._length = config.atr_length
        self._factor = config.atr_factor
        self._seed: list[float] = []
        self._atr: float | None = None
        self._prior_close: float | None = None
        self._upper: float | None = None
        self._lower: float | None = None
        self.line: float | None = None
        self.direction = 1

    def update(self, price: float, high: float, low: float) -> int | None:
        previous_close = self._prior_close
        self._prior_close = price
        tr = high - low if previous_close is None else max(high - low, high - previous_close, previous_close - low)
        if self._atr is None:
            self._seed.append(tr)
            if len(self._seed) < self._length:
                return None
            self._atr = sum(self._seed) / self._length
            self._seed.clear()
        else:
            self._atr += (tr - self._atr) / self._length

        mid = (high + low) / 2
        distance = self._factor * self._atr
        upper, lower = mid + distance, mid - distance
        previous_line = self.line
        if previous_line is not None:
            if upper >= self._upper and previous_close <= self._upper:
                upper = self._upper
            if lower <= self._lower and previous_close >= self._lower:
                lower = self._lower
            if previous_line == self._upper:
                self.direction = -1 if price > upper else 1
            else:
                self.direction = 1 if price < lower else -1
        self._upper, self._lower = upper, lower
        self.line = lower if self.direction == -1 else upper
        return self.direction


class DiSpread:
    """Wilder 正负 DI 差，ADX 仅用于显示的平滑不参与交易。"""

    def __init__(self, length: int) -> None:
        self.length=length
        self._previous: tuple[float,float,float] | None=None
        self._seed: list[tuple[float,float,float]]=[]
        self._smooth: tuple[float,float,float] | None=None

    def update(self, close: float, high: float, low: float) -> float | None:
        previous,self._previous=self._previous,(close,high,low)
        if previous is None:
            return None
        prior_close,prior_high,prior_low=previous
        up,down=high-prior_high,prior_low-low
        sample=(max(high-low,high-prior_close,prior_close-low),
                up if up>0 and up>down else 0.,down if down>0 and down>up else 0.)
        if self._smooth is None:
            self._seed.append(sample)
            if len(self._seed)<self.length:
                return None
            self._smooth=tuple(sum(values)/self.length for values in zip(*self._seed))
            self._seed.clear()
        else:
            self._smooth=tuple(old+(new-old)/self.length for old,new in zip(self._smooth,sample,strict=True))
        tr,plus,minus=self._smooth
        return (plus-minus)/tr if tr>0 else None


class EliteVotes:
    """十项有权重的信号形成净分，方向确认后一直保持至反侧确认。"""

    def __init__(self, config: EliteVotingTrendConfig) -> None:
        self.cfg=config
        self._trend=SupertrendLine(config)
        self._cti: deque[float]=deque(maxlen=config.cti_length+1)
        self._alma: deque[float]=deque(maxlen=config.alma_length)
        center=config.alma_offset*(config.alma_length-1)
        width=config.alma_length/config.alma_sigma
        self._alma_weights=tuple(exp(-((i-center)/width)**2/2) for i in range(config.alma_length))
        self._weight_total=sum(self._alma_weights)
        if not self._weight_total:
            raise ValueError("ALMA weights underflow")
        self._stc_fast,self._stc_slow=Ema(config.stc_fast),Ema(config.stc_slow)
        self._gun1,self._gun2=Ema(config.gunxo_first),Ema(config.gunxo_second)
        self._dema1,self._dema2=Ema(config.dema_length),Ema(config.dema_length)
        self._dmi,self._dmi_loop=DiSpread(config.dmi_length),DiSpread(config.dmi_loop_length)
        self._loop_ema=Ema(config.dmi_loop_ema)
        self._mm=Ema(config.mm_length)
        self._ranges: deque[tuple[float,float]]=deque(maxlen=max(config.mm_length,config.stoch_length))
        self._to_fast,self._to_slow=Ema(config.trend_oscillator_length),Ema(2*config.trend_oscillator_length)
        self.confirmation=0
        self.final_trend=0
        self.score=0

    def _range_percent(self, close: float, length: int) -> float | None:
        recent=list(self._ranges)[-length:]
        high=max(h for h,_ in recent)
        low=min(l for _,l in recent)
        return 100*(close-low)/(high-low) if high>low else None

    def _confirm(self, score: int) -> tuple[bool,bool]:
        raw=2 if score>4 else 1 if score>1 else -2 if score<-4 else -1 if score<-1 else 0
        if raw>0:
            self.confirmation=self.confirmation+1 if self.confirmation>=0 else 0
        elif raw<0:
            self.confirmation=self.confirmation-1 if self.confirmation<=0 else 0
        if abs(self.confirmation)>=2 and raw:
            self.final_trend=raw
        return self.final_trend>0,self.final_trend<0

    def update(self, close: float, high: float, low: float) -> tuple[bool,bool]:
        cfg=self.cfg
        direction=self._trend.update(close,high,low)
        trend=-direction if direction is not None else -1
        self._alma.append(close)
        alma_vote=0
        if len(self._alma)==cfg.alma_length:
            alma=sum(p*w for p,w in zip(self._alma,self._alma_weights,strict=True))/self._weight_total
            alma_vote=2*(int(close>alma)-int(close<alma))
        self._cti.append(close)
        cti_vote=0
        if len(self._cti)==self._cti.maxlen:
            lagged,*recent=self._cti
            mean=sum(recent)/cfg.cti_length
            std=(sum((price-mean)**2 for price in recent)/cfg.cti_length)**.5
            if std>0:
                cti=(mean-lagged)/std
                cti_vote=int(cti>cfg.cti_threshold)-int(cti<-cfg.cti_threshold)
        stc=self._stc_fast.update(close)-self._stc_slow.update(close)
        gun1,gun2=self._gun1.update(close),self._gun2.update(close)
        first=self._dema1.update(close)
        dema=2*first-self._dema2.update(first)
        di=self._dmi.update(close,high,low)
        dema_vote=0 if di is None else 2*(int(close>dema and di>0)-int(close<dema and di<0))
        loop=self._dmi_loop.update(close,high,low)
        loop_vote=0
        if loop is not None:
            smoothed=self._loop_ema.update(loop)
            loop_vote=1 if smoothed>cfg.dmi_upper else -1 if smoothed<cfg.dmi_lower else 0
        self._ranges.append((high,low))
        mm=self._range_percent(close,cfg.mm_length)
        mm_avg=self._mm.update(close)
        mm_vote=0 if mm is None else int(mm>cfg.mm_threshold and close>mm_avg)-int(mm<100-cfg.mm_threshold and close<mm_avg)
        oscillator=self._to_fast.update(close)-self._to_slow.update(close)
        stoch=self._range_percent(close,cfg.stoch_length)
        stoch_vote=0
        if stoch is not None:
            norm=(stoch-50)/50
            stoch_vote=1 if stoch>cfg.stoch_threshold and norm>cfg.stoch_neutral else -1 if stoch<cfg.stoch_threshold and norm<cfg.stoch_lower else 0
        self.score=(trend+alma_vote+cti_vote+2*(int(stc>0)-int(stc<0))
                    +int(close>max(gun1,gun2))-int(close<min(gun1,gun2))
                    +dema_vote+mm_vote+loop_vote+int(oscillator>0)-int(oscillator<0)+stoch_vote)
        return self._confirm(self.score)


class EliteVotingTrend(Strategy):
    def __init__(self, config: EliteVotingTrendConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not 0 <= config.alma_offset <= 1 or not config.alma_sigma > 0:
            raise ValueError("Invalid ALMA weights")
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

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if self._exit_latched and order is not None and order.is_reduce_only:
            # 终结的拒单释放平仓门闩，下根按真实剩余仓位重试。
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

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
        self._signal = EliteVotes(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False
