# SPDX-License-Identifier: MPL-2.0
# © MagnetickAI
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

from collections import deque
from nautilus_trader.model.enums import bar_aggregation_to_str
import json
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


STRATEGY_SLUG = "capitulation-detector-strategy"


class CapitulationSixFactorReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    minimum_score: PositiveInt = 4
    require_volume_spike: bool = True
    slow_ema_length: PositiveInt = 38
    fast_ema_length: PositiveInt = 5
    trend_min_bars: PositiveInt = 12
    accel_min_bars: PositiveInt = 3
    volume_length: PositiveInt = 20
    volume_multiple: PositiveFloat = 2.0
    body_length: PositiveInt = 10
    body_multiple: PositiveFloat = 1.5
    atr_length: PositiveInt = 20
    extension_multiple: PositiveFloat = 2.0
    use_stop_loss: bool = True
    use_take_profit: bool = True
    stop_atr: PositiveFloat = 2.0
    target_atr: PositiveFloat = 3.0
    use_time_filter: bool = False
    start_minute_of_day: int = 570
    end_minute_of_day: int = 930
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class SideClock:
    """保留最近一次严格高于/低于 EMA 的根。相等根只计龄，不重置。"""

    def __init__(self):
        self.above = self.below = None

    def update(self, index, difference):
        if difference > 0:
            self.above = index
        elif difference < 0:
            self.below = index

    def since_above(self, index, count):
        return self.above is not None and index - self.above >= count

    def since_below(self, index, count):
        return self.below is not None and index - self.below >= count


class SwingCount:
    """当前根和前一根都需形成相同方向的局部突破。"""

    def __init__(self, sign):
        self.sign = sign
        self.samples = deque(maxlen=4)
        self.extreme = None
        self.count = 0

    def update(self, value, reset):
        self.samples.append(self.sign * value)
        if len(self.samples) == 4:
            three, two, one, current = self.samples
            if current > one and current > two and one > two and one > three:
                self.count = self.count + 1 if self.extreme is None or current > self.extreme else 1
                self.extreme = current
        if reset:
            self.extreme, self.count = None, 0
        return self.count >= 3


class Signal:
    def __init__(self, config):
        spec = config.bar_type.spec
        if spec.step != 1 or bar_aggregation_to_str(spec.aggregation) != "DAY":
            raise ValueError("Expected a UTC daily bar interval")
        if not 0 <= config.start_minute_of_day <= 1439 or not 0 <= config.end_minute_of_day <= 1439:
            raise ValueError("Session endpoints must be minutes within one UTC day")
        self.c = config
        self.slow = Ema(config.slow_ema_length)
        self.fast = Ema(config.fast_ema_length)
        self.atr = Atr(config.atr_length)
        self.volumes = deque(maxlen=config.volume_length)
        self.bodies = deque(maxlen=config.body_length)
        self.slow_clock, self.fast_clock = SideClock(), SideClock()
        self.low, self.high = SwingCount(-1), SwingCount(1)
        self.levels = SourceLevels()
        self.prev_diff = None
        self.index = -1
        self.side = 0
        self.scores = (0, 0)

    def observe_position(self, side):
        self.side = side

    def update(self, bar, historical=False):
        if not historical:
            self.levels.advance()
        c = self.c
        o, h, l, close, volume = (p.as_double() for p in (bar.open, bar.high, bar.low, bar.close, bar.volume))
        self.index += 1
        slow_diff, fast_diff = close - self.slow.update(close), close - self.fast.update(close)
        self.slow_clock.update(self.index, slow_diff)
        self.fast_clock.update(self.index, fast_diff)
        bullish_persist = self.slow_clock.since_above(self.index, c.trend_min_bars)
        bearish_persist = self.slow_clock.since_below(self.index, c.trend_min_bars)
        bullish_accel = bullish_persist and self.fast_clock.since_above(self.index, c.accel_min_bars)
        bearish_accel = bearish_persist and self.fast_clock.since_below(self.index, c.accel_min_bars)
        body = abs(close - o)
        self.volumes.append(volume)
        self.bodies.append(body)
        vol_spike = len(self.volumes) == self.volumes.maxlen and volume >= sum(self.volumes) / len(self.volumes) * c.volume_multiple
        body_expanded = len(self.bodies) == self.bodies.maxlen and body >= sum(self.bodies) / len(self.bodies) * c.body_multiple
        atr = self.atr.update(bar)
        extended = atr is not None and atr > 0 and abs(slow_diff) >= c.extension_multiple * atr
        previous, self.prev_diff = self.prev_diff, slow_diff
        swing_low = self.low.update(l, previous is not None and previous <= 0 < slow_diff)
        swing_high = self.high.update(h, previous is not None and previous >= 0 > slow_diff)
        bull = sum((bullish_persist, bullish_accel, vol_spike, body_expanded, extended and slow_diff < 0, swing_low))
        bear = sum((bearish_persist, bearish_accel, vol_spike, body_expanded, extended and slow_diff > 0, swing_high))
        self.scores = (bull, bear)
        if historical or self.side or (c.require_volume_spike and not vol_spike):
            return None
        if c.use_time_filter:
            # Binance 日线源开盘时间为 UTC 00:00，配置可明确覆盖该时刻。
            if c.start_minute_of_day != 0:
                return None
        side = 1 if bull >= c.minimum_score and close < o and slow_diff < 0 else (
            -1 if bear >= c.minimum_score and close > o and slow_diff > 0 else 0)
        if not side:
            return None
        if atr is not None:
            stop = close - side * c.stop_atr * atr if c.use_stop_loss else None
            target = close + side * c.target_atr * atr if c.use_take_profit else None
            self.levels.put(side, stop, target)
        else:
            self.levels.next.pop(side, None)
        return side

    def protection_hit(self, position, bar):
        return self.levels.touched(position, bar)

    def save(self):
        return {"source": json.dumps(self.levels.serialize()).encode()}

    def load(self, state):
        if "source" in state:
            self.levels.load(json.loads(state["source"]))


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




class SourceLevels:
    """在本根使用此前保护价，并单独保存下一根各方向的候选价。"""

    def __init__(self) -> None:
        self.next = {}
        self.active = {}

    def advance(self) -> None:
        self.active = self.next.copy()

    def put(self, side: int, stop: float, target: float) -> None:
        self.next[side] = (stop, target)

    def touched(self, position, bar) -> bool:
        side = 1 if position.is_long else -1
        prices = self.active.get(side)
        if prices is None:
            return False
        stop, target = prices
        high, low = bar.high.as_double(), bar.low.as_double()
        if side > 0:
            return (stop is not None and low <= stop) or (target is not None and high >= target)
        return (stop is not None and high >= stop) or (target is not None and low <= target)

    def serialize(self) -> dict:
        return self.next

    def load(self, state: dict) -> None:
        self.next = {int(side): prices for side, prices in state.items()}


class CapitulationSixFactorReversal(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: CapitulationSixFactorReversalConfig) -> None:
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
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        self._signals.observe_position(side)
        target = self._signal(bar)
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

    def on_save(self) -> dict[str, bytes]:
        return self._signals.save()

    def on_load(self, state: dict[str, bytes]) -> None:
        self._signals.load(state)
