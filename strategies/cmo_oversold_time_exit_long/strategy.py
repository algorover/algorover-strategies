from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CmoOversoldTimeExitLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cmo_period: PositiveInt = 9
    buy_threshold: float = -50.0
    sell_threshold: float = 50.0
    max_hold_bars: PositiveInt = 5
    warmup_days: PositiveInt = 60


class CmoOversoldTimeExitLong(Strategy):
    """Chande Momentum Oscillator oversold long with time-based exit.

    FMZ index 3100 (Adaptive-Trend-Following-Strategy-Based-on-Momentum-Oscillator.md).
    CMO uses Pine ``sumUp = sma(up, period) * period`` formula. Enter long when
    ``cmo < -50``; exit when ``cmo > 50`` or bars since entry >= 5. Long only.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-13: logic review; CMO formula and barssince exit match Pine.
    """

    def __init__(self, config: CmoOversoldTimeExitLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._up_sma = SimpleMovingAverage(config.cmo_period)
        self._down_sma = SimpleMovingAverage(config.cmo_period)
        self._closes: deque[float] = deque(maxlen=int(config.cmo_period) + 2)
        self._in_trade = False
        self._bars_since_buy = 0
        self._exit_requested = False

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
        cmo, buy_signal, sell_signal = self._advance(bar, trade=True)
        if cmo is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if buy_signal:
            self._bars_since_buy = 0
        else:
            self._bars_since_buy += 1

        time_exit = self._bars_since_buy >= int(self.config.max_hold_bars)
        self._exit_requested = self._exit_requested or sell_signal or (is_long and time_exit)
        target = 0 if self._exit_requested else 1 if buy_signal or self._in_trade else None
        if self._has_pending(target):
            return

        if is_long:
            if self._exit_requested:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # 开仓若已撤销且仍然空仓，清除本地提交状态。
        self._in_trade = False
        self._exit_requested = False
        if buy_signal and not self._in_trade:
            if self._enter(close):
                self._in_trade = True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float | None, bool, bool]:
        close = bar.close.as_double()
        buy_signal = sell_signal = False
        cmo: float | None = None

        if len(self._closes) >= 1:
            change = close - self._closes[-1]
            up = change if change > 0.0 else 0.0
            down = -change if change < 0.0 else 0.0
            self._up_sma.update_raw(up)
            self._down_sma.update_raw(down)

        self._closes.append(close)

        if self._up_sma.initialized and self._down_sma.initialized:
            period = int(self.config.cmo_period)
            sum_up = float(self._up_sma.value) * period
            sum_down = float(self._down_sma.value) * period
            total = sum_up + sum_down
            cmo = 0.0 if total == 0.0 else 100.0 * (sum_up - sum_down) / total
            if trade:
                buy_signal = cmo < float(self.config.buy_threshold)
                sell_signal = cmo > float(self.config.sell_threshold)

        return cmo, buy_signal, sell_signal

    def _has_pending(self, target: int | None = None) -> bool:
        """卖出或持仓超时先撤开仓单，保留已在途的 reduce-only 退出。"""
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        for order in pending:
            if order.is_reduce_only:
                continue
            if target is not None and (target != 1 or self.portfolio.is_net_long(trade_id)) and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """按当前权益和敞口快照计算开仓量，平仓仍使用实际持仓量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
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
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="cmo-oversold-time-exit-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cmo-oversold-time-exit-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._up_sma.reset()
        self._down_sma.reset()
        self._closes.clear()
        self._in_trade = False
        self._bars_since_buy = 0
        self._exit_requested = False
