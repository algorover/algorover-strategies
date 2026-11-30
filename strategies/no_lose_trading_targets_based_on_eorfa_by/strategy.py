# 原始逻辑作者：Mustafaozver。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, PositionSide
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

STRATEGY_SLUG = "no-lose-trading-targets-based-on-eorfa-by"


class EorfaAreaTargetFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt
    limit: float
    tolerance: float
    fibo_236: float
    fibo_382: float
    fibo_618: float
    fibo_764: float
    entry_base_quantity: PositiveFloat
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

class EorfaAreaSignal:
    """用 VWAP 归一化振荡、持续区间与固定比例计算市场目标。"""

    def __init__(self, config: EorfaAreaTargetFlipConfig) -> None:
        self._config=config
        self._raw: deque[float]=deque(maxlen=3)
        self._smooth: deque[float]=deque(maxlen=config.length)
        self._ema=Ema(config.length)
        self._day: int | None=None
        self._vol=self._total=0.0
        self._buy_signal=self._sell_signal=False
        self._buy_area=self._sell_area=False
        self._area_low: float | None=None
        self._area_high: float | None=None
        self._range_high: float | None=None
        self._range_low: float | None=None
        self._previous_buy_reset: float | None=None
        self._previous_sell_reset: float | None=None
        self._previous_bounds_sum: float | None=None
        self.oscillator: float | None=None

    def update(self, close: float, opening: float, high: float, low: float, volume: float, day: int) -> tuple[int,float | None]:
        ref=(close+high+low)/3
        current=self._oscillator(ref,volume,day)
        previous,self.oscillator=self.oscillator,current
        change=current-previous if current is not None and previous is not None else 0.0
        prior_buy,prior_sell=self._buy_signal,self._sell_signal
        self._buy_signal=current is not None and current<-self._config.limit and change>0
        self._sell_signal=current is not None and current>self._config.limit and change<0

        bases=((opening+high+low+close)/4,ref,(high+low)/2,opening,close)
        self._buy_area=self._buy_area or prior_buy
        self._sell_area=self._sell_area or prior_sell
        self._area_low=self._area_low if self._sell_area and self._area_low is not None else min(bases)
        self._area_high=self._area_high if self._buy_area and self._area_high is not None else max(bases)
        self._range_high=max(self._range_high if self._range_high is not None else 0,high) if self._sell_area else high
        self._range_low=min(self._range_low if self._range_low is not None else 0,low) if self._buy_area else low
        buy_reset=self._range_low+(self._area_high-self._range_low)*self._config.fibo_764
        sell_reset=self._area_low+(self._range_high-self._area_low)*self._config.fibo_236
        prior_sell_reset=self._previous_sell_reset if self._previous_sell_reset is not None else low
        prior_buy_reset=self._previous_buy_reset if self._previous_buy_reset is not None else high
        self._previous_buy_reset,self._previous_sell_reset=buy_reset,sell_reset
        if self._area_low>=min(close,opening) or self._buy_signal or prior_sell_reset>close:
            self._sell_area=False
        if self._area_high<=max(close,opening) or self._sell_signal or prior_buy_reset<close:
            self._buy_area=False

        upper=self._area_high if self._buy_area else self._range_high if self._sell_area else ref
        lower=self._area_low if self._sell_area else self._range_low if self._buy_area else ref
        previous_sum,self._previous_bounds_sum=self._previous_bounds_sum,upper+lower
        if lower<=0 or upper/lower<=1+self._config.tolerance or previous_sum!=upper+lower:
            return 0,None
        ratio=(close-lower)/(upper-lower)
        if self._buy_area and self._config.fibo_236<ratio<self._config.fibo_382 and change>0:
            return 1,lower+(upper-lower)*self._config.fibo_618
        if self._sell_area and self._config.fibo_618<ratio<self._config.fibo_764 and change<0:
            return -1,lower+(upper-lower)*self._config.fibo_382
        return 0,None

    def _oscillator(self, ref: float, volume: float, day: int) -> float | None:
        if self._day!=day:
            self._day=day
            self._vol=self._total=0.0
        self._vol+=volume
        self._total+=ref*volume
        if self._vol<=0:
            return None
        self._raw.append(ref+self._total/self._vol)
        if len(self._raw)<3:
            return None
        smooth=sum(i*x for i,x in enumerate(self._raw,1))/6
        average=self._ema.update(smooth)
        self._smooth.append(smooth)
        if len(self._smooth)<self._smooth.maxlen:
            return None
        mean=sum(self._smooth)/len(self._smooth)
        variance=sum((x-mean)**2 for x in self._smooth)/len(self._smooth)
        return (smooth-average)/sqrt(variance) if variance>0 else None


class EorfaAreaTargetFlip(Strategy):
    def __init__(self, config: EorfaAreaTargetFlipConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.length<2 or not isfinite(config.limit) or config.limit<=0 or not isfinite(config.tolerance) or config.tolerance<0:
            raise ValueError("Invalid oscillator window or thresholds")
        if not 0 < config.fibo_236 < config.fibo_382 < config.fibo_618 < config.fibo_764 < 1:
            raise ValueError("Source ratios must be ordered inside zero and one")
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
        self._last_price = price
        direction, self._candidate_target = self._signal.update(price, float(bar.open), float(bar.high), float(bar.low), float(bar.volume), (bar.ts_event - self.config.bar_type.spec.timedelta.value) // 86_400_000_000_000)
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        stop_hit = any(self._stop_hit(position, price) for position in positions)
        if stop_hit:
            self._blocked_direction = direction
            self._exit_latched = True
            self._reversal = None
        # 源 strategy.order 只在空仓发单；信号后锁定目标至实仓离场。
        if positions:
            direction = 0
        close_long = self._target is not None and price > self._target
        close_short = self._target is not None and price < self._target
        side = None
        if direction and direction != self._blocked_direction:
            side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if positions and not self._exit_latched:
            position = positions[0]
            long_position = position.side == PositionSide.LONG
            opposing = side == (OrderSide.SELL if long_position else OrderSide.BUY)
            exit_signal = close_long if long_position else close_short
            if opposing or exit_signal:
                self._exit_latched = True
                self._reversal = side if opposing else None
                self._reversal_ts = bar.ts_event
        if self._exit_latched:
            if self._reversal is not None and bar.ts_event - self._reversal_ts > self.config.bar_type.spec.timedelta.value:
                self._reversal = None
            if working or inflight:
                # 部分成交后先撤未成交入场，终结后根据真实仓位提交只减仓订单。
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
            self._clear_exit()

        if positions or working or inflight:
            return
        if side is not None:
            self._blocked_direction = direction
            self._submit_entry(price, side)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._target = None
            if not self._exit_latched:
                self._blocked_direction = 0

    def _clear_exit(self) -> None:
        self._reversal = None
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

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

    def _submit_entry(self, price: float, side: OrderSide) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 原始定量为固定基础资产单位。将其折成共享函数的名义额倍率，
            # 超过当前权益上限时由共享定量拒绝，保留原单位而不静默截断。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = (
                float(self.config.entry_base_quantity) * price / budget if budget > 0 else 1.0
            )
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
        self._target = self._candidate_target
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = EorfaAreaSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._target: float | None = None
        self._candidate_target: float | None = None
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
