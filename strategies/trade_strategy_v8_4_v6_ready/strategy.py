from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timezone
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


STRATEGY_SLUG = "trade-strategy-v8-4-v6-ready"


class TaipeiSweepPressureTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 5
    pivot_right: PositiveInt = 2
    volume_length: PositiveInt = 20
    volume_multiple: PositiveFloat = 1.2
    minimum_pressure: PositiveFloat = 0.65
    use_session: bool = True
    risk_pct: PositiveFloat = 1.0
    max_position_pct: PositiveFloat = 100.0
    trail_r: PositiveFloat = 1.5
    use_atr_trail: bool = True
    atr_multiple: PositiveFloat = 3.0
    cap_mode: str = 'tighten'
    cap_volume_multiple: PositiveFloat = 2.5
    cap_min_r: PositiveFloat = 1.0
    use_time_stop: bool = True
    time_stop_bars: PositiveInt = 15
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 2000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0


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


class Sma:
    def __init__(self, length: int) -> None:
        self.values = deque(maxlen=length)

    def update(self, value: float | None) -> float | None:
        if value is not None:
            self.values.append(value)
        if len(self.values) == self.values.maxlen:
            return sum(self.values) / len(self.values)
        return None


class Pivots:
    def __init__(self, left: int, right: int) -> None:
        self.left = left
        self.window = deque(maxlen=left + right + 1)
        self.high = self.low = None

    def update(self, high: float, low: float) -> None:
        self.window.append((high, low))
        if len(self.window) != self.window.maxlen:
            return
        items = tuple(self.window)
        h, l = items[self.left]
        left, right = items[:self.left], items[self.left + 1:]
        # 右边同值时保留更新的枢轴候选。
        if all(h >= v for v, _ in left) and all(h > v for v, _ in right):
            self.high = h
        if all(l <= v for _, v in left) and all(l < v for _, v in right):
            self.low = l


class Signal:
    def __init__(self, config) -> None:
        self.config = config
        if config.cap_mode not in {"close", "tighten", "off"} or not 0 < config.max_position_pct <= 100:
            raise ValueError("Invalid source protection mode or notional cap")
        self.pivots = Pivots(config.pivot_left, config.pivot_right)
        self.volume_average = Sma(config.volume_length)
        self.atr = Atr(14)
        self.tick_size = None
        self.position = None
        self.position_key = None
        self.held_bars = 0
        self.pending = self.entry_risk = self.stop = self.active = None
        self.trail = False
        self.risk_fraction = 0.0
        self.candidate = None

    def observe_position(self, side, position) -> None:
        self.position = position
        key = str(position.id) if position is not None else None
        if key == self.position_key:
            if key is not None:
                self.held_bars += 1
            return
        self.position_key = key
        self.held_bars = 0
        self.stop = self.entry_risk = None
        self.trail = False
        if position is not None and self.pending is not None and self.pending[0] == side:
            self.stop = self.pending[1]
            self.entry_risk = side * (float(position.avg_px_open) - self.stop)
            # 初次见到实成仓位只登记价，当前根不能用该新价触发。
            self.held_bars = -1

    def update(self, bar, historical: bool = False) -> int | None:
        c = self.config
        opened, high, low, close, volume = (v.as_double() for v in (bar.open, bar.high, bar.low, bar.close, bar.volume))
        self.pivots.update(high, low)
        avg_volume = self.volume_average.update(volume)
        atr = self.atr.update(bar)
        self.active = self.stop if self.held_bars >= 0 else None
        if historical:
            return None
        if self.position is not None:
            if self.held_bars < 0:
                self.held_bars = 0
            side = 1 if self.position.is_long else -1
            average = float(self.position.avg_px_open)
            profit = side * (close - average)
            wick = high - max(opened, close) if side > 0 else min(opened, close) - low
            if self.stop is not None and self.entry_risk is not None:
                if not self.trail and profit >= self.entry_risk * c.trail_r:
                    self.trail = True
                if self.trail:
                    self._tighten(side, average)
                    if c.use_atr_trail and atr is not None:
                        self._tighten(side, close - side * atr * c.atr_multiple)
                cap = (avg_volume is not None and volume > c.cap_volume_multiple * avg_volume
                       and wick >= abs(close - opened) * 1.5)
                if cap and self.entry_risk and profit / self.entry_risk >= c.cap_min_r:
                    if c.cap_mode == "close":
                        return 0
                    if c.cap_mode == "tighten" and atr is not None:
                        self._tighten(side, close - side * atr)
            if c.use_time_stop and self.held_bars >= c.time_stop_bars and profit < 0:
                return 0
            return None
        if not self.tick_size or avg_volume is None or volume <= c.volume_multiple * avg_volume or high <= low:
            return None
        if c.use_session and not self._in_session(bar):
            return None
        side = 0
        if self.pivots.low is not None and low < self.pivots.low < close and close > opened:
            if (close - low) / (high - low) >= c.minimum_pressure:
                side = 1
        elif self.pivots.high is not None and close < self.pivots.high < high and close < opened:
            if (high - close) / (high - low) >= c.minimum_pressure:
                side = -1
        if not side:
            return None
        stop = low - self.tick_size if side > 0 else high + self.tick_size
        distance = side * (close - stop)
        if distance <= 0:
            return None
        self.candidate = (side, stop)
        self.risk_fraction = min(c.risk_pct / 100 * close / distance, c.max_position_pct / 100)
        return side

    def mark_entry_submitted(self) -> None:
        self.pending = self.candidate

    @staticmethod
    def _in_session(bar) -> bool:
        # 源使用台北 15:00 至次日 03:00，对应 UTC 07:00 至 19:00。
        period_ns = int(bar.bar_type.spec.timedelta.total_seconds()) * 1_000_000_000
        open_ns = (bar.ts_event - 1) // period_ns * period_ns
        opened = datetime.fromtimestamp(open_ns // 1_000_000_000, tz=timezone.utc)
        return 7 <= opened.hour < 19

    def _tighten(self, side: int, value: float) -> None:
        if side * value > side * self.stop:
            self.stop = value

    def source_notional(self, equity: float, price: float, multiplier: float) -> float:
        return equity * self.risk_fraction

    def protection_hit(self, position, bar) -> bool:
        if self.active is None:
            return False
        return bar.low.as_double() <= self.active if position.is_long else bar.high.as_double() >= self.active

    def save(self) -> dict[str, bytes]:
        return {"source_stop_state": json.dumps((self.position_key, self.held_bars, self.pending,
                                                self.entry_risk, self.stop, self.trail)).encode()}

    def load(self, state: dict[str, bytes]) -> None:
        default = b"[null,0,null,null,null,false]"
        (self.position_key, self.held_bars, self.pending,
         self.entry_risk, self.stop, self.trail) = json.loads(state.get("source_stop_state", default))


class TaipeiSweepPressureTrail(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: TaipeiSweepPressureTrailConfig) -> None:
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
        self._signals.tick_size = float(self.instrument.price_increment)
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
        self._signals.mark_entry_submitted()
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
