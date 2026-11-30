# 原始逻辑作者：Jayadev Rana。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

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

STRATEGY_SLUG = "confluence-rank-trend-strategy"


class ConfluenceRankTrendConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt
    slow_length: PositiveInt
    rsi_length: PositiveInt
    efficiency_length: PositiveInt
    efficiency_full: float
    rank_length: PositiveInt
    rank_floor: float
    rank_ceiling: float
    volume_length: PositiveInt
    entry_score: float
    exit_score: float
    allow_long: bool
    allow_short: bool
    atr_length: PositiveInt
    atr_multiplier: float
    base_risk_pct: float
    max_risk_pct: float
    source_leverage: float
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
class WilderRsi:
    def __init__(self, rsi_length: int) -> None:
        self.rsi_length = rsi_length
        self._previous_close = None
        self._seed_count = 0
        self._gain = 0.0
        self._loss = 0.0
        self.rsi: float | None = None

    def update(self, close: float) -> float | None:
        """返回 Wilder RSI，首批涨跌平均尚未齐备时返回 None。"""
        previous = self._previous_close
        self._previous_close = close
        if previous is None:
            return None

        gain, loss = max(close - previous, 0.0), max(previous - close, 0.0)
        length = self.rsi_length
        if self._seed_count < length:
            self._seed_count += 1
            self._gain += gain
            self._loss += loss
            if self._seed_count < length:
                return None
            self._gain /= length
            self._loss /= length
        else:
            self._gain = (self._gain * (length - 1) + gain) / length
            self._loss = (self._loss * (length - 1) + loss) / length
        if self._loss == 0:
            self.rsi = 100.0
        else:
            self.rsi = 100.0 - 100.0 / (1.0 + self._gain / self._loss)
        return self.rsi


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



def _clamp(value: float) -> float:
    return max(0.0,min(1.0,value))


class ConfluenceRank:
    """按趋势、动量、效率、波动排名及量能分别计算两侧分数。"""

    def __init__(self, config: ConfluenceRankTrendConfig) -> None:
        self.config=config
        self._fast=Ema(config.fast_length)
        self._slow=Ema(config.slow_length)
        self._rsi=WilderRsi(config.rsi_length)
        self._atr=WilderAtr(config.atr_length)
        self._closes: deque[float]=deque(maxlen=config.efficiency_length+1)
        self._ranks: deque[float]=deque(maxlen=config.rank_length)
        self._volumes: deque[float]=deque(maxlen=config.volume_length)
        self._prior: tuple[float,float] | None=None
        self._index=-1

    def update(self, close: float, opening: float, high: float, low: float, volume: float) -> tuple[float | None, float, float, bool, bool]:
        cfg=self.config
        self._index+=1
        fast,slow=self._fast.update(close),self._slow.update(close)
        rsi=self._rsi.update(close)
        self._atr.update(high,low,close)
        atr=self._atr.value
        rank=50.
        if atr is not None:
            if len(self._ranks)==cfg.rank_length:
                rank=100*sum(value<=atr for value in self._ranks)/cfg.rank_length
            self._ranks.append(atr)
        regime=20.
        if rank<cfg.rank_floor:
            regime*=rank/cfg.rank_floor
        elif rank>cfg.rank_ceiling:
            regime*=_clamp((100-rank)/(100-cfg.rank_ceiling))
        self._closes.append(close)
        change,efficiency=0.,0.
        if len(self._closes)==self._closes.maxlen:
            prices=list(self._closes)
            change=close-prices[0]
            path=sum(abs(a-b) for a,b in zip(prices,prices[1:]))
            efficiency=20*_clamp(abs(change)/(path*cfg.efficiency_full)) if path else 0.
        self._volumes.append(volume)
        vol_avg=sum(self._volumes)/cfg.volume_length if len(self._volumes)==cfg.volume_length else 0.
        participation=20*_clamp(volume/vol_avg-.5) if vol_avg>0 else 0.
        long_part=10. if vol_avg<=0 else participation if close>opening else 0.
        short_part=10. if vol_avg<=0 else participation if close<opening else 0.
        long_score=short_score=0.
        if rsi is not None:
            long_score=(10*(int(close>slow)+int(fast>slow)) + 20*_clamp((rsi-50)/20)
                        + (efficiency if change>0 else 0) + regime + long_part)
            short_score=(10*(int(close<slow)+int(fast<slow)) + 20*_clamp((50-rsi)/20)
                         + (efficiency if change<0 else 0) + regime + short_part)
        prior,self._prior=self._prior,(long_score,short_score)
        warm=self._index>max(cfg.slow_length,cfg.rank_length)
        buy=bool(warm and prior is not None and cfg.allow_long and prior[0]<cfg.entry_score<=long_score)
        sell=bool(warm and prior is not None and not buy and cfg.allow_short and prior[1]<cfg.entry_score<=short_score)
        return (None if atr is None else cfg.atr_multiplier*atr),long_score,short_score,buy,sell


class ConfluenceRankTrend(Strategy):
    def __init__(self, config: ConfluenceRankTrendConfig) -> None:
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
        distance, long_score, short_score, long_cross, short_cross = self._signal.update(
            price, float(bar.open), float(bar.high), float(bar.low), float(bar.volume),
        )
        if not allow_orders or self.instrument is None:
            return
        self._last_price = price
        positions, working, inflight = self._execution_state()
        if positions:
            position = positions[0]
            is_long = position.side == PositionSide.LONG
            score = long_score if is_long else short_score
            if distance is not None:
                candidate = price - distance if is_long else price + distance
                if self._trail is None:
                    previous = next((float(o.trigger_price) for o in working if o.is_reduce_only and
                                     "source-exit" in (getattr(o, "tags", None) or ())), candidate)
                    self._trail = previous
                self._trail = max(self._trail,candidate) if is_long else min(self._trail,candidate)
            entry = float(position.avg_px_open)
            loss = self.config.stop_loss_pct / 100
            risk_hit = price <= entry*(1-loss) if is_long else price >= entry*(1+loss)
            if risk_hit or score < self.config.exit_score:
                self._exit_latched = True
        elif not working and not inflight:
            self._exit_latched = self._close_requested = False
            self._trail = None
            self._cancel_requested.clear()
            if distance is None or distance <= 0:
                return
            if long_cross or short_cross:
                side = OrderSide.BUY if long_cross else OrderSide.SELL
                self._trail = price-distance if long_cross else price+distance
                self._submit_entry(price,side,distance,long_score if long_cross else short_score)
            return
        self._reconcile_protection()

    def _execution_state(self):
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return (self.cache.positions_open(**filters), self.cache.orders_open(**filters),
                self.cache.orders_inflight(**filters))

    def _request_cancel(self, order) -> None:
        # 等原单终结才提交新停止价，避免剩余数量同时被两个停止单引用。
        if order.client_order_id not in self._cancel_requested:
            self._cancel_requested.add(order.client_order_id)
            self.cancel_order(order)

    def _reconcile_protection(self) -> None:
        if self.instrument is None or self._last_price <= 0:
            return
        positions, working, inflight = self._execution_state()
        stops = [order for order in working if order.is_reduce_only and
                 "source-exit" in (getattr(order, "tags", None) or ())]
        position = positions[0] if positions else None
        if position is not None and self._trail is not None:
            trigger = self.instrument.make_price(self._trail)
            if (float(trigger) <= 0 or
                    (position.side == PositionSide.LONG and float(trigger) >= self._last_price) or
                    (position.side == PositionSide.SHORT and float(trigger) <= self._last_price)):
                # 若有效原生腿仍挂着，先让其按已有触发价工作。
                if not stops:
                    self._exit_latched = True
                else:
                    trigger = None
        else:
            trigger = None

        if self._exit_latched:
            for order in working:
                if not order.is_reduce_only or order in stops:
                    self._request_cancel(order)
            if position is not None and not working and not inflight and not self._close_requested:
                self._close_requested = True
                self.close_position(position, reduce_only=True)
            return
        if position is None:
            for order in stops:
                self._request_cancel(order)
            return
        if trigger is None:
            return
        if stops:
            for order in stops:
                if order.trigger_price != trigger or order.leaves_qty != position.quantity:
                    self._request_cancel(order)
            return
        if any(order.is_reduce_only for order in (*working,*inflight)):
            return
        # 开仓只成交一部分时也保护已到账的数量；后续成交再撤换。
        side = OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY
        self.submit_order(self.order_factory.stop_market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=position.quantity,
            trigger_price=trigger, reduce_only=True, tags=["source-exit"],
        ))

    def on_position_opened(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            last_price = getattr(event, "last_px", None)
            if last_price is not None:
                self._last_price = float(last_price)
            self._reconcile_protection()

    def on_position_changed(self, event) -> None:
        self.on_position_opened(event)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        # 若停止腿和残余入场竞争，旧仓归零仍须撤余单。
        if self._execution_state()[1] or self._execution_state()[2]:
            self._exit_latched = True
        self._reconcile_protection()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            self._reconcile_protection()

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only:
            self._exit_latched = True
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def _submit_entry(self, price: float, side: OrderSide, distance: float, score: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            progress = _clamp((score-self.config.entry_score) / max(100-self.config.entry_score,1))
            risk_pct = self.config.base_risk_pct + (self.config.max_risk_pct-self.config.base_risk_pct)*progress
            nominal = snapshot.current_equity * min(
                risk_pct * price / (100*distance), self.config.source_leverage,
            )
            equity_budget = snapshot.current_equity * float(self.config.leverage)
            multiplier = nominal/equity_budget if equity_budget > 0 else 1.0
            decision = capital_fraction_decision(
                strategy_size_multiplier=multiplier,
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
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = ConfluenceRank(self.config)
        self._last_bar_ns = -1
        self._last_price = 0.0
        self._trail: float | None = None
        self._cancel_requested = set()
        self._exit_latched = self._close_requested = False
