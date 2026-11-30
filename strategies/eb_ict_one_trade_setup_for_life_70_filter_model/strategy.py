from __future__ import annotations

from collections import deque
import json
from nautilus_trader.model.enums import bar_aggregation_to_str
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


STRATEGY_SLUG = "eb-ict-one-trade-setup-for-life-70-filter-model"


class SweepDisplacementGapRetestConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reward_to_risk: PositiveFloat = 1.5
    minimum_score: PositiveFloat = 85.0
    ema_length: PositiveInt = 200
    pivot_length: PositiveInt = 5
    atr_length: PositiveInt = 14
    stop_atr_buffer: PositiveFloat = 0.4
    use_kill_zones: bool = True
    use_trend_filter: bool = True
    use_rejection: bool = True
    max_setup_bars: PositiveInt = 40
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.005
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.01


class Setup:
    """顺序保留扫线、位移、缺口、结构突破和一次性交易标记。"""

    def __init__(self, direction, index, price, opened_hour, traded):
        self.direction, self.index, self.price = direction, index, price
        self.opened_hour, self.traded = opened_hour, traded
        self.displacement = self.mss = self.bos = False
        self.gap = None


class Signal:
    def __init__(self, config):
        spec = config.bar_type.spec
        if spec.step != 1 or bar_aggregation_to_str(spec.aggregation) != "HOUR":
            raise ValueError("Expected an hourly UTC bar interval")
        self.c = config
        self.ema = Ema(config.ema_length)
        self.ema_samples = deque(maxlen=6)
        self.atr = Atr(config.atr_length)
        self.bodies = deque(maxlen=20)
        self.highs = deque(maxlen=20)
        self.lows = deque(maxlen=20)
        self.pivots = deque(maxlen=2 * config.pivot_length + 1)
        self.pivot_high = self.pivot_low = None
        self.index = -1
        self.setup = None
        self.last_traded = None
        self.levels = SourceLevels()
        self.tick_size = 0.0

    def _pivot_update(self, high, low):
        self.pivots.append((high, low))
        if len(self.pivots) < self.pivots.maxlen:
            return
        n = self.c.pivot_length
        center_high, center_low = self.pivots[n]
        # 同值时以最右侧为枢轴，右侧必须严格落在中心价内。
        if all(h <= center_high if i < n else h < center_high for i, (h, _) in enumerate(self.pivots) if i != n):
            self.pivot_high = center_high
        if all(l >= center_low if i < n else l > center_low for i, (_, l) in enumerate(self.pivots) if i != n):
            self.pivot_low = center_low

    def _session(self, ts):
        if not self.c.use_kill_zones:
            return True
        # 源未显式指定时区，目标 Binance 品种按 UTC 开盘小时处理。
        hour = (ts - 1) // (3600 * 10**9) % 24
        return 7 <= hour < 12 or 13 <= hour < 20

    def update(self, bar, historical=False):
        if not historical:
            self.levels.advance()
        c = self.c
        self.index += 1
        o, h, l, close = (p.as_double() for p in (bar.open, bar.high, bar.low, bar.close))
        self.bodies.append(abs(close - o))
        ema = self.ema.update(close)
        self.ema_samples.append(ema)
        atr = self.atr.update(bar)
        self._pivot_update(h, l)
        opened_hour = (bar.ts_event - 1) // (3600 * 10**9)
        if self._session(bar.ts_event):
            if self.pivot_low is not None and l < self.pivot_low < close:
                self.setup = Setup(1, self.index, l, opened_hour, self.last_traded == [1, opened_hour])
            if self.pivot_high is not None and h > self.pivot_high > close:
                self.setup = Setup(-1, self.index, h, opened_hour, self.last_traded == [-1, opened_hour])
        previous_h, previous_l = tuple(self.highs), tuple(self.lows)
        self.highs.append(h)
        self.lows.append(l)
        setup = self.setup
        if setup is None:
            return None
        side = setup.direction
        alive = self.index - setup.index <= c.max_setup_bars
        if alive and atr is not None and len(self.bodies) == 20:
            body = side * (close - o)
            if body > sum(self.bodies) / 20 * 1.8 and h - l > atr * .8:
                setup.displacement = True
        if len(previous_h) < 2:
            return None
        if setup.displacement and side > 0 and l > previous_h[-2]:
            setup.gap = (self.index, previous_h[-2], l)
        if setup.displacement and side < 0 and h < previous_l[-2]:
            setup.gap = (self.index, h, previous_l[-2])
        sequence, sign = (previous_h, 1) if side > 0 else (previous_l, -1)
        if alive and sign * close > max(sign * value for value in sequence[-10:]):
            setup.mss = True
        if alive and setup.mss and sign * close > max(sign * value for value in sequence):
            setup.bos = True
        if setup.gap is None:
            return None
        age, gap_low, gap_high = setup.gap
        retest = self.index - age <= 25 and (l <= gap_high and close > gap_low if side > 0 else h >= gap_low and close < gap_high)
        score = 25 + 20 * setup.displacement + 10 + 20 * setup.mss + 15 * setup.bos + 10 * retest
        trend = not c.use_trend_filter or (len(self.ema_samples) == 6 and side * (close - ema) > 0 and side * (ema - self.ema_samples[0]) > 0)
        reject = not c.use_rejection or (side * (close - o) > 0 and side * close > side * sequence[-1])
        if historical or setup.traded or not (score >= c.minimum_score and retest and setup.mss and setup.bos and trend and reject) or atr is None:
            return None
        stop = (min(setup.price, l) if side > 0 else max(setup.price, h)) - side * atr * c.stop_atr_buffer
        risk = side * (close - stop)
        if risk <= self.tick_size:
            return None
        setup.traded = True
        self.last_traded = [side, setup.opened_hour]
        self.levels.put(side, stop, close + side * risk * c.reward_to_risk)
        return side

    def protection_hit(self, position, bar):
        return self.levels.touched(position, bar)

    def save(self):
        return {"source": json.dumps([self.last_traded, self.levels.serialize()]).encode()}

    def load(self, state):
        if "source" in state:
            self.last_traded, levels = json.loads(state["source"])
            self.levels.load(levels)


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


class SweepDisplacementGapRetest(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: SweepDisplacementGapRetestConfig) -> None:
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
