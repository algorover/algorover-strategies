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


STRATEGY_SLUG = "crt-liquidity-sweep-strategy-sol-5-min"


class SolUtcRangeSweepReclaimConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    range_minutes: PositiveInt = 240
    require_normal: bool = True
    min_body_pct: float = 15.0
    max_body_pct: PositiveFloat = 80.0
    max_wick_imbalance: PositiveFloat = 2.5
    timeout_bars: PositiveInt = 150
    require_inside_range: bool = True
    use_quick_reclaim: bool = True
    reclaim_bars: int = 1
    use_sweep_extreme: bool = True
    allow_longs: bool = True
    allow_shorts: bool = True
    trend_method: str = 'regression'
    trend_ema_length: PositiveInt = 200
    trend_regression_length: PositiveInt = 50
    min_slope_pct: float = 0.0
    reward_to_risk: PositiveFloat = 2.0
    stop_buffer_ticks: int = 0
    use_atr_buffer: bool = False
    atr_length: PositiveInt = 14
    atr_buffer_multiplier: float = 0.2
    use_atr_sweep_filter: bool = False
    max_sweep_atr: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class RangeCandle:
    """仅当完整 UTC 区间结束才发布高低，避免把中途预热当完整区间。"""

    def __init__(self, step, window):
        self.step = step
        self.window = window
        self.bucket = None
        self.last = None
        self.complete = False
        self.ohlc = None

    def update(self, ts, open_, high, low, close):
        open_ns = (ts - 1) // self.step * self.step
        bucket = open_ns // self.window
        finished = None
        if bucket != self.bucket:
            if self.complete and self.last + self.step == (self.bucket + 1) * self.window:
                finished = (self.bucket, self.ohlc)
            self.bucket = bucket
            self.complete = open_ns == bucket * self.window
            self.ohlc = (open_, high, low, close)
        else:
            self.complete = self.complete and self.last + self.step == open_ns
            first, old_high, old_low, _ = self.ohlc
            self.ohlc = (first, max(old_high, high), min(old_low, low), close)
        self.last = open_ns
        return finished


class Sweep:
    """保留初次扫线根、全段极值和全段波幅条件。"""

    def __init__(self):
        self.start = None
        self.extreme = None
        self.valid = True

    def update(self, index, breached, point, candle_ok, max_age, extreme):
        if self.start is not None and max_age is not None and index - self.start > max_age:
            self.start = self.extreme = None
            self.valid = True
            return False
        if self.start is None and breached:
            self.start = index
            self.extreme = point
        if self.start is not None:
            self.extreme = extreme(self.extreme, point)
            self.valid = self.valid and candle_ok
        return breached

    def armed(self):
        return self.start is not None and self.valid


class Signal:
    def __init__(self, config):
        if config.range_minutes not in (15, 30, 60, 120, 240, 360, 720, 1440):
            raise ValueError("Unsupported UTC range length")
        if config.bar_type.spec.step != 5 or bar_aggregation_to_str(config.bar_type.spec.aggregation) != "MINUTE":
            raise ValueError("Expected a five-minute bar interval")
        if config.trend_method not in ("off", "ema", "regression") or min(config.trend_ema_length, config.trend_regression_length) < 2:
            raise ValueError("Invalid trend settings")
        if config.reclaim_bars < 0 or config.stop_buffer_ticks < 0:
            raise ValueError("Reclaim length and stop buffer must be nonnegative")
        self.c = config
        self.tick_size = 0.0
        self.step_ns = 5 * 60 * 10**9
        self.aggregate = RangeCandle(self.step_ns, config.range_minutes * 60 * 10**9)
        self.atr = Atr(config.atr_length)
        self.ema = Ema(config.trend_ema_length)
        self.regression = deque(maxlen=config.trend_regression_length)
        self.levels = SourceLevels()
        self.range = None
        self.range_id = None
        self.done_range = None
        self.index = -1
        self.side = 0
        self.below, self.above = Sweep(), Sweep()
        self.last_break = None

    def observe_position(self, side):
        self.side = side

    def _normal(self, o, h, l, c):
        body = abs(c - o) * 100 / (h - l) if h > l else 0
        up, down = h - max(o, c), min(o, c) - l
        wick = max(up, down) / min(up, down) if min(up, down) > 0 else 1000
        return self.c.min_body_pct <= body <= self.c.max_body_pct and wick <= self.c.max_wick_imbalance

    def _trend(self, close):
        c = self.c
        ema = self.ema.update(close)
        self.regression.append(close)
        if c.trend_method == "off":
            return True, True
        if c.trend_method == "ema":
            ready = self.index + 1 >= c.trend_ema_length
            return ready and close > ema, ready and close < ema
        n = self.regression.maxlen
        if len(self.regression) < n or close == 0:
            return False, False
        mean_index = (n - 1) / 2
        slope = sum((i - mean_index) * v for i, v in enumerate(self.regression)) / (n * (n * n - 1) / 12)
        slope_pct = slope * 100 / abs(close)
        return slope_pct > c.min_slope_pct, slope_pct < -c.min_slope_pct

    def update(self, bar, historical=False):
        if not historical:
            self.levels.advance()
        self.index += 1
        c = self.c
        o, h, l, close = (p.as_double() for p in (bar.open, bar.high, bar.low, bar.close))
        previous_atr = self.atr.average.value
        atr = self.atr.update(bar)
        trend_long, trend_short = self._trend(close)
        completed = self.aggregate.update(bar.ts_event, o, h, l, close)
        if completed is not None:
            bucket, (first, high, low, last) = completed
            if not c.require_normal or self._normal(first, high, low, last):
                self.range_id, self.range = bucket, (low, high)
                self.below, self.above = Sweep(), Sweep()
                self.last_break = None
        if self.range is None or self.range_id == self.done_range:
            return None
        low, high = self.range
        prior_ready = previous_atr is not None and previous_atr > 0
        candle_ok = not c.use_atr_sweep_filter or (prior_ready and h - l <= previous_atr * c.max_sweep_atr)
        age = c.reclaim_bars if c.use_quick_reclaim else None
        below_breach = self.below.update(self.index, c.allow_longs and l < low, l, candle_ok, age, min)
        above_breach = self.above.update(self.index, c.allow_shorts and h > high, h, candle_ok, age, max)
        if below_breach or above_breach:
            self.last_break = self.index
        inside = not c.require_inside_range or low < close < high
        long = self.below.armed() and close > low and close > o and inside and trend_long
        short = self.above.armed() and close < high and close < o and inside and trend_short
        atr_ready = (not c.use_atr_buffer or atr is not None) and (not c.use_atr_sweep_filter or prior_ready)
        if (long or short) and atr_ready and self.side == 0:
            side = 1 if long else -1
            extreme = (self.below.extreme if long else self.above.extreme) if c.use_sweep_extreme else (l if long else h)
            buffer = c.stop_buffer_ticks * self.tick_size
            if c.use_atr_buffer:
                buffer += atr * c.atr_buffer_multiplier
            stop = extreme - side * buffer
            risk = side * (close - stop)
            if risk > 0 and not historical:
                self.done_range = self.range_id
                self.levels.put(side, stop, close + side * risk * c.reward_to_risk)
                return side
        elif not c.use_quick_reclaim and self.last_break is not None and self.index - self.last_break > c.timeout_bars:
            if not historical:
                self.done_range = self.range_id
        return None

    def protection_hit(self, position, bar):
        return self.levels.touched(position, bar)

    def save(self):
        return {"source": json.dumps({"done_range": self.done_range, "levels": self.levels.serialize()}).encode()}

    def load(self, state):
        if "source" in state:
            payload = json.loads(state["source"])
            self.done_range = payload["done_range"]
            self.levels.load(payload["levels"])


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
        return low <= stop or high >= target if side > 0 else high >= stop or low <= target

    def serialize(self) -> dict:
        return self.next

    def load(self, state: dict) -> None:
        self.next = {int(side): prices for side, prices in state.items()}


class SolUtcRangeSweepReclaim(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: SolUtcRangeSweepReclaimConfig) -> None:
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
        self._signals.tick_size = float(self.instrument.price_increment)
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
