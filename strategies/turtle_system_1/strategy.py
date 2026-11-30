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


STRATEGY_SLUG = "turtle-system-1"


class StockTurtleFrozenUnitRiskConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_length: PositiveInt = 20
    exit_length: PositiveInt = 10
    atr_length: PositiveInt = 20
    risk_pct: PositiveFloat = 2.0
    add_atr: PositiveFloat = 0.5
    max_entries: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 85
    initial_capital: PositiveFloat = 100000.0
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




class Signal:
    def __init__(self, config) -> None:
        if not 1 <= config.max_entries <= 4:
            raise ValueError("The source permits one through four units")
        self.config = config
        self.atr = Atr(config.atr_length)
        self.entry = deque(maxlen=config.entry_length)
        self.exit = deque(maxlen=config.exit_length)
        self.entries = set()
        self.side = 0
        self.current_n = None
        self.locked_n = self.locked_stop = self.next_add = None
        self.units = 0

    def observe_position(self, side: int) -> None:
        self.side = side

    def update(self, bar, historical: bool = False) -> int | None:
        close, high, low = (v.as_double() for v in (bar.close, bar.high, bar.low))
        self.current_n = self.atr.update(bar)
        entry_high = max((h for h, _ in self.entry), default=None)
        entry_low = min((l for _, l in self.entry), default=None)
        exit_high = max((h for h, _ in self.exit), default=None)
        exit_low = min((l for _, l in self.exit), default=None)
        self.entry.append((high, low))
        self.exit.append((high, low))
        if historical:
            return None
        if self.side == 0:
            self.locked_n = self.locked_stop = self.next_add = None
            self.units = 0
            if self.current_n is None or self.current_n <= 0 or entry_high is None:
                return None
            side = 1 if close > entry_high else -1 if close < entry_low else 0
            if side:
                self.units = 1
                self.locked_n = self.current_n
                self.locked_stop = close - side * 2 * self.locked_n
                self.next_add = close + side * self.config.add_atr * self.locked_n
                return side
            return None
        channel_exit = close < exit_low if self.side > 0 and exit_low is not None else self.side < 0 and exit_high is not None and close > exit_high
        if channel_exit:
            return 0
        # 加仓门槛始终用首单冻结的 N，而每次股数用当根 N 重新计算。
        if (self.next_add is not None and self.units < self.config.max_entries
                and close * self.side >= self.next_add * self.side):
            self.units += 1
            self.next_add += self.side * self.config.add_atr * self.locked_n
            return self.side
        return None

    def source_notional(self, equity: float, price: float, multiplier: float) -> float:
        if self.current_n is None or self.current_n <= 0:
            return 0
        qty = max(1, int(equity * self.config.risk_pct / 100 / (2 * self.current_n * multiplier)))
        return qty * price * multiplier

    def protection_hit(self, position, bar) -> bool:
        if self.locked_stop is None:
            return False
        return (bar.low.as_double() <= self.locked_stop if position.is_long
                else bar.high.as_double() >= self.locked_stop)

    def save(self) -> dict[str, bytes]:
        return {"unit_state": json.dumps(
            (self.locked_n, self.locked_stop, self.next_add, self.units, sorted(self.entries))
        ).encode()}

    def load(self, state: dict[str, bytes]) -> None:
        self.locked_n, self.locked_stop, self.next_add, self.units, entries = json.loads(
            state.get("unit_state", b"[null,null,null,0,[]]")
        )
        self.entries = set(entries)


class StockTurtleFrozenUnitRisk(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: StockTurtleFrozenUnitRiskConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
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
        if position is not None and target == side:
            if 0 < len(self._signals.entries) < self.config.max_entries:
                self._enter(target, price)
            return
        if target is None or target == side:
            return
        if position is not None:
            if target:
                self._deferred_entry = (position.id, target, price)
            self.close_position(position, reduce_only=True)
        elif target:
            self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and not self._positions():
            self._signals.entries.clear()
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
                rounder=lambda raw: instrument.make_qty(int(raw) if c.instrument_id.venue.value == "ALPACA" else raw, round_down=True),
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

    def on_order_filled(self, event) -> None:
        # 部分成交即占一层。同一开仓订单的后续成交只推进实际仓量，不再计层。
        opening = self._opening
        if opening is not None and event.client_order_id == opening.client_order_id:
            self._signals.entries.add(str(event.client_order_id))
