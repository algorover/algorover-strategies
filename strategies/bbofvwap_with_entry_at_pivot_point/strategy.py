# 原逻辑作者 ediks123，MPL-2.0。
from __future__ import annotations

from collections import deque
from statistics import mean, pstdev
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


STRATEGY_SLUG = "bbofvwap-with-entry-at-pivot-point"


class BbofvwapWithEntryAtPivotPointConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    band_period: PositiveInt = 50
    band_multiplier: PositiveFloat = 2.0
    pivot_period: str = 'week'
    partial_mode: str = 'upper_down'
    risk_capital_pct: PositiveFloat = 10.0
    source_stop_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.9
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Signal:
    """按自然日计算 VWAP，按已结束的日或周计算枢轴。"""

    DAY_NS = 86_400_000_000_000

    def __init__(self, config: BbofvwapWithEntryAtPivotPointConfig) -> None:
        self.config = config
        if config.pivot_period not in ("day", "week"):
            raise ValueError("pivot_period must be day or week")
        if config.partial_mode not in ("upper_down", "fib_up", "fib_down"):
            raise ValueError("Unsupported partial exit mode")
        self.band_window = deque(maxlen=config.band_period)
        self.day: int | None = None
        self.period: int | None = None
        self.running_high = self.running_low = self.running_close = 0.0
        self.volume = self.weighted = 0.0
        self.pivot: float | None = None
        self.fib_r3: float | None = None
        self.vwap: float | None = None
        self.basis: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None
        self.partial = False
        self.flatten = False

    @staticmethod
    def _cross(previous: float | None, before: float | None, now: float | None,
               boundary: float | None, direction: int) -> bool:
        if previous is None or before is None or now is None or boundary is None:
            return False
        return direction * (now - boundary) > 0 and direction * (previous - before) <= 0

    def update(self, bar: Bar) -> int | None:
        hi, lo, cl, volume = (v.as_double() for v in (bar.high,bar.low,bar.close,bar.volume))
        before, basis, upper, lower, fib = self.vwap, self.basis, self.upper, self.lower, self.fib_r3
        day = (bar.ts_event - 1) // self.DAY_NS
        if day != self.day:
            self.day, self.volume, self.weighted = day, 0.0, 0.0
        # UTC 周从周一开始；午夜收盘线仍属于刚结束的周期。
        period = day if self.config.pivot_period == "day" else (day + 3) // 7
        if period != self.period:
            if self.period is not None:
                self.pivot = (self.running_high + self.running_low + self.running_close) / 3.0
                self.fib_r3 = self.pivot + self.running_high - self.running_low
            self.period, self.running_high, self.running_low = period, hi, lo
        else:
            self.running_high, self.running_low = max(hi,self.running_high), min(lo,self.running_low)
        self.running_close = cl

        self.volume += volume
        self.weighted += (hi + lo + cl) * volume / 3.0
        self.vwap = self.weighted / self.volume if self.volume > 0 else None
        if self.vwap is not None:
            self.band_window.append(self.vwap)
        if len(self.band_window) == self.config.band_period:
            self.basis = mean(self.band_window)
            width = self.config.band_multiplier * pstdev(self.band_window)
            self.upper, self.lower = self.basis + width, self.basis - width
        self.flatten = self._cross(before, lower, self.vwap, self.lower, -1)
        mode = self.config.partial_mode
        if mode == "upper_down":
            self.partial = self._cross(before, upper, self.vwap, self.upper, -1)
        else:
            self.partial = self._cross(before, fib, self.vwap, self.fib_r3, 1 if mode == "fib_up" else -1)
        if self.pivot is not None and cl >= self.pivot and self._cross(before, basis, self.vwap, self.basis, 1):
            return 1
        return None


class BbofvwapWithEntryAtPivotPoint(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: BbofvwapWithEntryAtPivotPointConfig) -> None:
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
        if position is not None and self._signals.flatten and self._eligible_position(position):
            target = 0
        if target != self._rejected_target:
            self._rejected_target = None
        # 反手指令只在产生它的这根 K 线有效。
        self._deferred_entry = None
        if position is not None and self._stop_hit(position, bar):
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
        if position is not None and target != 0 and self._signals.partial and self._eligible_position(position) and price > float(position.avg_px_open):
            self._close_partial(position, price)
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
                strategy_size_multiplier=min(c.risk_capital_pct / c.source_stop_pct, 1.0),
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

    def _eligible_position(self, position) -> bool:
        # 原脚本的 >=1 检查用基础资产单位，交易所张数先乘合约乘数。
        return float(position.quantity) * float(self.instrument.multiplier) >= 1.0

    def _close_partial(self, position, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            quantity = round_order_quantity(
                raw_quantity=float(position.quantity) / 3.0,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            validate_order_minimums(
                quantity=float(quantity), price=price, contract_multiplier=float(instrument.multiplier),
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            # 小额分批单可能不满足交易所最小单，保留余仓的全平分支。
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error,
            )
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.SELL,
            quantity=quantity, reduce_only=True,
        )
        self.submit_order(order, position_id=position.id)
