# 原逻辑作者 theasgard / moonshot-indicator (ms), 2021。
from __future__ import annotations

import json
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


STRATEGY_SLUG = "moonshot-hypertrender-supertrend-strategy"


class EthThreeTrendVoteReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_first: PositiveInt = 10
    atr_second: PositiveInt = 11
    atr_third: PositiveInt = 12
    factor_first: PositiveFloat = 1.0
    factor_second: PositiveFloat = 2.0
    factor_third: PositiveFloat = 3.0
    trend_length: PositiveInt = 233
    long_stop_pct: float = 1.0
    short_stop_pct: float = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.05
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.1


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




class Supertrend:
    def __init__(self, length: int, factor: float) -> None:
        self.atr = Atr(length)
        self.factor = factor
        self.upper = self.lower = self.line = self.up = None

    def update(self, bar):
        previous_close = self.atr.close
        atr = self.atr.update(bar)
        if atr is None:
            return None, None
        high, low, close = (v.as_double() for v in (bar.high, bar.low, bar.close))
        middle = (high + low) / 2
        new_upper, new_lower = middle + self.factor * atr, middle - self.factor * atr
        if self.upper is None:
            self.upper, self.lower, self.up = new_upper, new_lower, False
        else:
            was_upper = self.line == self.upper
            if new_upper < self.upper or previous_close > self.upper:
                self.upper = new_upper
            if new_lower > self.lower or previous_close < self.lower:
                self.lower = new_lower
            self.up = close > self.upper if was_upper else close >= self.lower
        self.line = self.lower if self.up else self.upper
        return self.line, self.up


class Signal:
    def __init__(self, config) -> None:
        self.config = config
        self.trend = Ema(config.trend_length)
        self.models = tuple(Supertrend(length, factor) for length, factor in (
            (config.atr_first, config.factor_first), (config.atr_second, config.factor_second),
            (config.atr_third, config.factor_third),
        ))
        self.previous = None
        self.exit_sides = ()
        self.position_key = None
        self.stop = self.active_stop = None

    def observe_position(self, side, position) -> None:
        key = str(position.id) if position is not None else None
        self.active_stop = self.stop if key is not None and key == self.position_key else None
        self.position_key = key
        self.stop = None
        if position is not None:
            pct = self.config.long_stop_pct if side > 0 else self.config.short_stop_pct
            self.stop = float(position.avg_px_open) * (1 - side * pct / 100)

    @staticmethod
    def _vote(votes, general):
        first, second, third = votes
        # and 的优先级使总趋势门只限制第二与第三的配对。
        return first and (second or third) or (second and third and general)

    def update(self, bar, historical: bool = False) -> int | None:
        lines, directions = zip(*(model.update(bar) for model in self.models), strict=True)
        trend = self.trend.update(bar.close.as_double())
        general_up = all(line is not None and line > trend for line in lines)
        general_down = all(line is not None and line < trend for line in lines)
        ups = tuple(direction is True for direction in directions)
        downs = tuple(direction is False for direction in directions)
        bull, bear = self._vote(ups, general_up), self._vote(downs, general_down)
        extreme_up, extreme_down = all(ups) and general_up, all(downs) and general_down
        previous, self.previous = self.previous, (bull, bear, extreme_up, extreme_down)
        self.exit_sides = ()
        if historical or previous is None:
            return None
        flip_up = (bull and not previous[0]) or (extreme_up and not previous[2])
        flip_down = (bear and not previous[1]) or (extreme_down and not previous[3])
        if flip_down or (general_up and (previous[0] or previous[2]) and any(downs)):
            self.exit_sides += (1,)
        if flip_up or (general_down and (previous[1] or previous[3]) and any(ups)):
            self.exit_sides += (-1,)
        if flip_up and general_up:
            return 1
        if flip_down and general_down:
            return -1
        return None

    def source_notional(self, equity: float, price: float, multiplier: float) -> float:
        return price * multiplier

    def protection_hit(self, position, bar) -> bool:
        if self.active_stop is None:
            return False
        return (bar.low.as_double() <= self.active_stop if position.is_long
                else bar.high.as_double() >= self.active_stop)

    def save(self) -> dict[str, bytes]:
        return {"prior_position_stop": json.dumps((self.position_key, self.stop)).encode()}

    def load(self, state: dict[str, bytes]) -> None:
        self.position_key, self.stop = json.loads(state.get("prior_position_stop", b"[null,null]"))


class EthThreeTrendVoteReversal(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: EthThreeTrendVoteReversalConfig) -> None:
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
