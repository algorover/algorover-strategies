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


STRATEGY_SLUG = "ssl-chaikin-bf"


class SslChaikinBfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    money_flow_period: PositiveInt = 20
    flow_upper: float = 0.04
    flow_lower: float = 0.02
    high_sma_period: PositiveInt = 12
    low_sma_period: PositiveInt = 13
    roc_period: PositiveInt = 13
    roc_pct: PositiveFloat = 4.0
    stop_mode: str = 'fixed'
    source_stop_pct: PositiveFloat = 2.0
    stop_atr_period: PositiveInt = 1
    stop_atr_factor: PositiveFloat = 1.5
    allow_longs: bool = True
    allow_shorts: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.9
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.99


class WilderRange:
    """真实波幅用简单均值播种，之后按 Wilder 递推。"""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value += (value - self.value) / self.length
        return self.value


class Protection:
    """保留入场信号时 ATR 和止损延后激活的规则。"""

    def __init__(self, *, mode: str, length: int, multiple: float, long_pct: float, short_pct: float) -> None:
        if mode not in ("fixed", "atr") or not 0 < long_pct < 100 or not 0 < short_pct < 100:
            raise ValueError("Invalid source stop settings")
        self.mode = mode
        self.atr = WilderRange(length)
        self.multiple = multiple
        self.pct = {1: long_pct, -1: short_pct}
        self._open_by_side: dict[int, float] = {}
        self._changed_at: dict[int, int] = {}
        self._levels: dict[int, float] = {}
        self.stance = 0
        self._position_key: tuple[PositionId, int] | None = None
        self.active_price: float | None = None
        self.bar_index = 0

    def advance(self, direction: int, opened: float, close: float, true_range: float) -> None:
        self.bar_index += 1
        atr = self.atr.update(true_range)
        if direction == 0:
            return
        self.stance = direction
        if self._open_by_side.get(direction) != opened:
            self._open_by_side[direction] = opened
            self._changed_at[direction] = self.bar_index
        self._levels.pop(-direction, None)
        if atr is not None:
            self._levels[direction] = close - direction * atr * self.multiple

    def hit(self, position, bar: Bar) -> bool:
        side = 1 if position.is_long else -1
        position_key = (position.id, position.ts_opened)
        if position_key != self._position_key:
            self._position_key, self.active_price = position_key, None
        active = self.active_price
        touched = active is not None and (
            bar.low.as_double() <= active if side == 1 else bar.high.as_double() >= active
        )
        # 本次计算提交的是下一根的保护价，先判定旧保护是否已在本根触发。
        activation = self._changed_at.get(side)
        if self.stance == side and activation is not None and self.bar_index > activation:
            if self.mode == "fixed":
                self.active_price = float(position.avg_px_open) * (1 - side * self.pct[side] / 100.0)
            else:
                self.active_price = self._levels.get(side)
        return touched


class Signal:
    """SSL 和 ROC 合流，Chaikin 交叉独立触发，价格保护由时间戳交叉激活。"""

    def __init__(self, config: SslChaikinBfConfig) -> None:
        self.config=config
        self.highs=deque(maxlen=config.high_sma_period)
        self.lows=deque(maxlen=config.low_sma_period)
        self.money_flow=deque(maxlen=config.money_flow_period)
        self.prices=deque(maxlen=config.roc_period+1)
        self.ssl_side=0
        self.previous_mf=None
        self.roc_ema=None
        self.last_up=self.last_down=0
        self.exit_sides=set()
        self.protection=Protection(mode=config.stop_mode,length=config.stop_atr_period,multiple=config.stop_atr_factor,
                                   long_pct=config.source_stop_pct,short_pct=config.source_stop_pct)

    def update(self, bar: Bar) -> int | None:
        c=self.config
        op,hi,lo,close=(v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
        self.highs.append(hi)
        self.lows.append(lo)
        previous=self.prices[-1] if self.prices else None
        self.prices.append(close)
        volume=bar.volume.as_double()
        flow=(2*close-lo-hi)/(hi-lo)*volume if hi>lo else 0
        self.money_flow.append((flow,volume))
        mf=None
        if len(self.money_flow)==self.money_flow.maxlen:
            total_volume=sum(v for _,v in self.money_flow)
            if total_volume>0:
                mf=sum(f for f,_ in self.money_flow)/total_volume
        old_mf,self.previous_mf=self.previous_mf,mf
        chaikin_up=old_mf is not None and mf is not None and old_mf<=c.flow_upper<mf
        chaikin_down=old_mf is not None and mf is not None and old_mf>=c.flow_lower>mf

        if len(self.prices)==self.prices.maxlen and self.prices[0]>0:
            roc=100*(close-self.prices[0])/self.prices[0]
            alpha=2/(max(c.roc_period//2,1)+1)
            self.roc_ema=roc if self.roc_ema is None else self.roc_ema+alpha*(roc-self.roc_ema)
        movement=self.roc_ema is not None and abs(self.roc_ema)>c.roc_pct/2
        bull_ssl=bear_ssl=False
        if len(self.highs)==self.highs.maxlen and len(self.lows)==self.lows.maxlen:
            hi_avg=sum(self.highs)/len(self.highs)
            lo_avg=sum(self.lows)/len(self.lows)
            if close>hi_avg:
                self.ssl_side=1
            elif close<lo_avg:
                self.ssl_side=-1
            delta=(hi_avg-lo_avg)*(-1 if self.ssl_side<0 else 1)
            bull_ssl,bear_ssl=delta>0,delta<0
        long=chaikin_up or bull_ssl and movement
        short=chaikin_down or bear_ssl and movement
        before=self.last_up-self.last_down
        if long:
            self.last_up=bar.ts_event
        if short:
            self.last_down=bar.ts_event
        after=self.last_up-self.last_down
        flip=1 if before<=0<after else -1 if before>=0>after else 0
        tr=hi-lo if previous is None else max(hi-lo,abs(hi-previous),abs(lo-previous))
        self.protection.advance(flip,op,close,tr)
        self.exit_sides.clear()
        if short and not c.allow_shorts:
            self.exit_sides.add(1)
        if long and not c.allow_longs:
            self.exit_sides.add(-1)
        if short and c.allow_shorts:
            return -1
        if long and c.allow_longs:
            return 1
        return None

    def protection_hit(self, position, bar: Bar) -> bool:
        return self.protection.hit(position,bar)


class SslChaikinBf(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: SslChaikinBfConfig) -> None:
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
