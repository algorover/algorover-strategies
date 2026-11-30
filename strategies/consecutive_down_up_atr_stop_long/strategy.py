from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


class _PineAtr:
    """Pine v5 RMA ATR used by the source exit."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            return self.value
        self.value = (self.value * (self.length - 1) + true_range) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


def _next_streak(previous_close: float | None, close: float, ups: float, downs: float) -> tuple[float, float]:
    if previous_close is None:
        return 0.0, 0.0
    if close > previous_close:
        return ups + 1.0, 0.0
    if close < previous_close:
        return 0.0, downs + 1.0
    return 0.0, 0.0


class ConsecutiveDownUpAtrStopLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    consecutive_bars_up: PositiveInt = 2
    consecutive_bars_down: PositiveInt = 3
    atr_length: PositiveInt = 7
    atr_stop_mult: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class ConsecutiveDownUpAtrStopLong(Strategy):
    """Long after consecutive down streak then consecutive up streak with dual stop.

    FMZ index 5503 (连续K线反转突破策略Consecutive-Candlestick-Reversal-Breakout-Strategy.md).
    Entry when ``dns[2] >= consecutiveBarsDown`` and ``ups >= consecutiveBarsUp``;
    stop at min of last three closes or ``high - 2*ATR(7)``. Long only. Source
    ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    2026-08-21 review: Pine RMA ATR + advance-before-exit; entry before exit on
    same bar (Pine if-block order).
    """

    def __init__(self, config: ConsecutiveDownUpAtrStopLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = _PineAtr(int(config.atr_length))
        self._closes: deque[float] = deque(maxlen=3)
        self._dns_history: deque[float] = deque(maxlen=3)
        self._prev_close: float | None = None
        self._ups = 0.0
        self._dns = 0.0
        self._active = False
        self._closing_protection = False
        self._protective_close_sent = False
        self._entry_order = None
        self._blocked_entry = False
        self._stop_loss = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if not state["entry"]:
            self._blocked_entry = False
        if self._closing_protection:
            self._drive_protective_exit()
            return
        if self._has_pending():
            return
        if self._active and not is_long:
            self._active = False
        close = bar.close.as_double()
        high = bar.high.as_double()
        if state["exit"] and is_long:
            self._closing_protection = True
            self._protective_close_sent = False
            self._drive_protective_exit()
            return
        if state["entry"] and not is_long and not self._active and not self._blocked_entry:
            if not self._enter(close):
                self._blocked_entry = True
                return
            self._active = True
            self._blocked_entry = True
            self._stop_loss = min(self._closes)
            atr = state.get("atr")
            if close < self._stop_loss or (
                atr is not None
                and close < high - float(self.config.atr_stop_mult) * atr
            ):
                # 同根开仓还未成交：先撤 opening，竞态成交后再按真实仓位平仓。
                self._closing_protection = True
                self._protective_close_sent = False
                self._drive_protective_exit()

    def on_order_rejected(self, event) -> None:
        self._report_protective_order_terminal(event, "rejected")

    def on_order_canceled(self, event) -> None:
        self._report_protective_order_terminal(event, "canceled")

    def _report_protective_order_terminal(self, event, outcome: str) -> None:
        """只报告保护未完成状态；venue 失败代码与恢复策略由 Runtime 判定。"""
        if not self._closing_protection:
            return
        order = self.cache.order(event.client_order_id)
        if order is None or not order.is_reduce_only:
            return
        # Runtime 原生 order event 保留权威拒/撤原因；日志仅报告策略仍锁定。
        self.log.error(
            f"Protective reduce-only order {outcome}; opening remains blocked until flat"
        )

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = {id(order): order for order in (*opened, *inflight)}
        order = self._entry_order
        # submit_order 后、Cache 首次可见前也要保留待撤的 opening 引用。
        if order is not None and not order.is_closed:
            pending[id(order)] = order
        return list(pending.values())

    def _drive_protective_exit(self) -> None:
        """保护意图直到开仓结束且真实仓位平掉，绝不虚构已成交状态。"""
        trade_id = self.config.instrument_id
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        is_long = self.portfolio.is_net_long(trade_id)
        if is_long:
            # 已有 reduce-only 余单先等其终态；拒单/取消后不逐 bar 无限重投。
            if not pending and not self._protective_close_sent:
                self.close_all_positions(trade_id, reduce_only=True)
                self._protective_close_sent = True
            return
        if pending:
            return
        order = self._entry_order
        if order is not None and not self._protective_close_sent:
            filled = order.filled_qty.as_double()
            if filled > 0:
                # FILLED 事件与 Portfolio 更新的短暂间隙仍不能宣布 flat。
                return
        self._closing_protection = False
        self._protective_close_sent = False
        self._entry_order = None
        self._active = False
        self._stop_loss = 0.0

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr = self._atr.update(high, low, close)
        dns_lag2 = self._dns_history[-2] if len(self._dns_history) >= 2 else 0.0
        self._ups, self._dns = _next_streak(self._prev_close, close, self._ups, self._dns)
        self._dns_history.append(self._dns)
        self._prev_close = close
        self._closes.append(close)
        if not trade:
            return None
        entry = (
            dns_lag2 >= float(self.config.consecutive_bars_down)
            and self._ups >= float(self.config.consecutive_bars_up)
            and not self._active
        )
        atr_exit = atr is not None and close < high - float(self.config.atr_stop_mult) * atr
        stop_exit = self._active and self._stop_loss > 0.0 and close < self._stop_loss
        return {
            "entry": entry,
            "exit": self._active and (stop_exit or atr_exit),
            "atr": atr,
        }

    def _has_pending(self) -> bool:
        return bool(self._pending_orders())

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._entry_order = order
        self.submit_order(order)
        return True

    def _qty(self, price: float):
        """按 Runtime 当前权益、已成交及未成交开仓敞口裁剪订单。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="consecutive-down-up-atr-stop-long", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="consecutive-down-up-atr-stop-long", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closing_protection = False
        self._protective_close_sent = False
        self._entry_order = None
        self._blocked_entry = False
        self._atr.reset()
        self._closes.clear()
        self._dns_history.clear()
        self._prev_close = None
        self._ups = 0.0
        self._dns = 0.0
        self._active = False
        self._stop_loss = 0.0
