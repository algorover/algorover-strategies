from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._signal.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)


class ConsecutiveMacdCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    long_take_profit_pct: PositiveFloat = 1.0
    long_stop_loss_pct: PositiveFloat = 1.0
    short_take_profit_pct: PositiveFloat = 1.0
    short_stop_loss_pct: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class ConsecutiveMacdCrossBracket(Strategy):
    """MACD cross long/short with percent brackets after stateful cross flags.

    FMZ index 3652 (Trading-Strategy-Based-on-Consecutive-MACD-Golden-and-Death-Crosses.md).
    Pine sets ``lastCrossUp``/``lastCrossDown`` sticky flags reset by opposite crosses,
    then ``strategy.entry`` on ``lastCrossUp and crossUp`` (and symmetric short). Brackets
    at ``close*(1±pct)`` on entry. Unused date-filter inputs omitted. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.

    Changelog:
    - 2026-08-17: Skip same-direction re-entry when already positioned; still refresh
      bracket prices on each signal bar to match Pine ``strategy.exit`` refresh.
    """

    def __init__(self, config: ConsecutiveMacdCrossBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _MacdEmaSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._last_cross_up = False
        self._last_cross_down = False
        self._pending_target = 0
        self._blocked_signal = 0
        self._closing_for_reversal = False
        self._protective_closing = False
        self._protective_close_sent = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_entry, short_entry = signals
        desired = 1 if long_entry else -1 if short_entry else 0
        if desired == 0:
            self._blocked_signal = 0
        elif desired != self._blocked_signal:
            self._pending_target = desired
            self._blocked_signal = 0
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._protective_closing:
            self._drive_protective_close()
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        if (is_long and (low <= self._stop_price or high >= self._take_profit_price)) or (
            is_short and (high >= self._stop_price or low <= self._take_profit_price)
        ):
            self._pending_target = 0
            self._protective_closing = True
            self._protective_close_sent = False
            self._drive_protective_close()
            self._stop_price = self._take_profit_price = 0.0
            return
        if self._pending_target:
            self._rebalance(self._pending_target, bar.close.as_double())

    def _drive_protective_close(self) -> None:
        """保护退出先撤增仓单，只发一次平仓并等真实仓位归零。"""
        trade_id = self.config.instrument_id
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
            if not self._protective_close_sent and not pending:
                self.close_all_positions(trade_id, reduce_only=True)
                self._protective_close_sent = True
            return
        if pending:
            return
        self._protective_closing = False
        self._protective_close_sent = False

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if (order.side != side or (desired == 1 and is_short) or (desired == -1 and is_long)) and not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            if self._closing_for_reversal:
                for order in pending:
                    if order.is_reduce_only and not order.is_pending_cancel:
                        self.cancel_order(order)
                if pending:
                    return
                self._closing_for_reversal = False
            self._pending_target = 0
            return
        if pending:
            return
        if is_long or is_short:
            if not self._closing_for_reversal:
                self._closing_for_reversal = True
                self._flatten()
            return
        self._closing_for_reversal = False
        self._pending_target = 0
        if not self._enter(side, price):
            self._blocked_signal = desired
            return
        # 真实交易所拒绝/取消后，同一连续信号也不得逐 bar 重投。
        self._blocked_signal = desired
        tp = float(self.config.long_take_profit_pct if desired == 1 else self.config.short_take_profit_pct) / 100.0
        sl = float(self.config.long_stop_loss_pct if desired == 1 else self.config.short_stop_loss_pct) / 100.0
        self._take_profit_price = price * (1.0 + tp if desired == 1 else 1.0 - tp)
        self._stop_price = price * (1.0 - sl if desired == 1 else 1.0 + sl)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_macd, prev_signal = self._prev_macd, self._prev_signal
        self._macd.update(close)
        if not self._macd.initialized:
            return None
        macd = self._macd.line
        signal = self._macd.signal
        cross_up = crossed_over(prev_macd, prev_signal, macd, signal)
        cross_down = crossed_under(prev_macd, prev_signal, macd, signal)
        if cross_up:
            self._last_cross_up = True
        elif cross_down:
            self._last_cross_up = False
        if cross_down:
            self._last_cross_down = True
        elif cross_up:
            self._last_cross_down = False
        self._prev_macd = macd
        self._prev_signal = signal
        if not trade:
            return None
        long_entry = self._last_cross_up and cross_up
        short_entry = self._last_cross_down and cross_down
        return long_entry, short_entry

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
                strategy_slug="consecutive-macd-cross-bracket", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="consecutive-macd-cross-bracket", instrument_id=str(self.config.instrument_id),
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
        self._protective_close_sent = False
        self._pending_target = 0
        self._blocked_signal = 0
        self._closing_for_reversal = False
        self._protective_closing = False
        self._macd = _MacdEmaSignal(
            int(self.config.macd_fast),
            int(self.config.macd_slow),
            int(self.config.macd_signal),
        )
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._last_cross_up = False
        self._last_cross_down = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
