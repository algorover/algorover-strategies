from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class CloseSmaRsiMacdMultiEntryConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_ma_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    warmup_days: PositiveInt = 90


class CloseSmaRsiMacdMultiEntry(Strategy):
    """Close vs slow SMA cross with independent RSI and MACD entries.

    FMZ index 3626 (Trend-Momentum-Based-Multi-Indicator-Moving-Average-Crossover-Strategy.md).
    Executable Pine v4: ``crossover(close,slowMA)`` long / ``crossunder(close,slowMA)`` close
    long; ``crossunder(slowMA,close)`` short / ``crossover(close,slowMA)`` close short; separate
    ``strategy.entry`` on RSI extremes and MACD line crosses. Fast SMA is plot-only. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Same-bar Pine ``entry``/``close`` ids are
    applied in source order to a net side, then one flatten/open (NETTING). ``shortSignal``
    equals ``buySignal`` so the SMA path nets flat on buy bars before RSI/MACD. ``notional_fraction``
    replaces Pine sizing.
    Changelog 2026-08-17 review: sequential Pine actions resolve to one net side per bar.
    """

    def __init__(self, config: CloseSmaRsiMacdMultiEntryConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._prev_close: float | None = None
        self._prev_slow: float | None = None
        self._prev_macd_line: float | None = None
        self._prev_signal_line: float | None = None
        self._pending_reversal: int | None = None
        self._sizing_rejected_side: int | None = None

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
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        current = 1 if is_long else -1 if is_short else 0
        side = current
        if signals is not None:
            buy_signal, sell_signal, short_signal, rsi_short, rsi_long, macd_long, macd_short = signals
            if buy_signal:
                side = 1
            if sell_signal and side == 1:
                side = 0
            if short_signal:
                side = -1
            if buy_signal and side == -1:
                side = 0
            if rsi_short:
                side = -1
            if rsi_long:
                side = 1
            if macd_long:
                side = 1
            if macd_short:
                side = -1
            if any(signals) and self._pending_reversal is not None:
                # 新信号覆盖旧反手；目标归零时清除延迟重入。
                self._pending_reversal = side if side != current and side != 0 else None

        # 确定性 sizing 拒绝只由不同目标或信号消退解除，同一信号不得逐 bar 重试。
        fresh_side = side if signals is not None and any(signals) else None
        if self._sizing_rejected_side is not None and fresh_side != self._sizing_rejected_side:
            self._sizing_rejected_side = None

        target = self._pending_reversal if self._pending_reversal is not None else side if signals is not None else None
        pending = self._has_pending(target)
        if self._pending_reversal is not None:
            if pending:
                return
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            enter_side = OrderSide.BUY if self._pending_reversal == 1 else OrderSide.SELL
            if self._sizing_rejected_side == self._pending_reversal:
                self._pending_reversal = None
                return
            if self._enter(enter_side, close):
                self._pending_reversal = None
            elif self._sizing_rejected_side is not None:
                self._pending_reversal = None
            return
        if signals is None:
            return

        if side == current:
            return
        if current != 0 and side != 0:
            # 单根反手信号先留存，已有委托只阻止本根执行，不丢目标。
            self._pending_reversal = side
        if pending:
            return
        if current != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if side != 0:
                self._pending_reversal = side
            return
        if side == 0:
            return
        if self._sizing_rejected_side == side:
            return
        self._enter(OrderSide.BUY if side == 1 else OrderSide.SELL, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_slow = self._prev_slow
        prev_macd = self._prev_macd_line
        prev_signal = self._prev_signal_line

        self._slow_ma.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        if not (
            self._slow_ma.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            self._commit_prev(close)
            return None

        slow = float(self._slow_ma.value)
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._commit_prev(close, slow, macd_line, None)
            return None

        signal_line = float(self._macd_signal.value)
        rsi = float(self._rsi.value)

        buy_signal = False
        sell_signal = False
        short_signal = False
        if prev_close is not None and prev_slow is not None:
            buy_signal = _crossed_over(prev_close, prev_slow, close, slow)
            sell_signal = _crossed_under(prev_close, prev_slow, close, slow)
            short_signal = _crossed_under(prev_slow, prev_close, slow, close)

        macd_buy = False
        macd_sell = False
        if prev_macd is not None and prev_signal is not None:
            macd_buy = _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
            macd_sell = _crossed_under(prev_macd, prev_signal, macd_line, signal_line)

        rsi_short = rsi > float(self.config.rsi_overbought)
        rsi_long = rsi < float(self.config.rsi_oversold)

        self._commit_prev(close, slow, macd_line, signal_line)

        if not trade:
            return None
        return buy_signal, sell_signal, short_signal, rsi_short, rsi_long, macd_buy, macd_sell

    def _commit_prev(
        self,
        close: float,
        slow: float | None = None,
        macd_line: float | None = None,
        signal_line: float | None = None,
    ) -> None:
        self._prev_close = close
        if slow is not None:
            self._prev_slow = slow
        if macd_line is not None:
            self._prev_macd_line = macd_line
        if signal_line is not None:
            self._prev_signal_line = signal_line

    def _has_pending(self, target: int | None = None) -> bool:
        """旧方向开仓先撤单；reduce-only 平仓保留至异步回报。"""
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        side = OrderSide.BUY if target == 1 else OrderSide.SELL if target == -1 else None
        opposite = (target == 1 and self.portfolio.is_net_short(trade_id)) or (target == -1 and self.portfolio.is_net_long(trade_id))
        for order in pending:
            if order.is_reduce_only:
                continue
            if target is not None and (side is None or order.side != side or opposite) and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            self._sizing_rejected_side = 1 if side == OrderSide.BUY else -1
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
        """通过共享 V3 sizing 计算开仓量；平仓路径继续使用实际持仓量。"""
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
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="close-sma-rsi-macd-multi-entry", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="close-sma-rsi-macd-multi-entry", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
        })
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pending_reversal = None
        self._sizing_rejected_side = None
        self._slow_ma.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._prev_close = None
        self._prev_slow = None
        self._prev_macd_line = None
        self._prev_signal_line = None
