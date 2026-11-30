from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._prev_close: float | None = None
        self._pending_gains: deque[float] = deque(maxlen=period)
        self._pending_losses: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._pending_gains.append(gain)
            self._pending_losses.append(loss)
            if len(self._pending_gains) < self.period:
                return None
            self._avg_gain = sum(self._pending_gains) / self.period
            self._avg_loss = sum(self._pending_losses) / self.period
        else:
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0.0:
            self.value = 100.0 if self._avg_gain > 0.0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value


class ConnorsRsi2Ma120FlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 2
    trend_ma_period: PositiveInt = 120
    fast_ma_period: PositiveInt = 5
    mid_ma_period: PositiveInt = 3
    slow_ma_period: PositiveInt = 2
    rsi_oversold: PositiveFloat = 10.0
    rsi_oversold_floor: PositiveFloat = 1.0
    rsi_overbought: PositiveFloat = 90.0
    rsi_overbought_cap: PositiveFloat = 98.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class ConnorsRsi2Ma120Flip(Strategy):
    """Larry Connors RSI(2) with SMA trend filter and MA cross exits.

    FMZ index 5623 (阻力与支撑带动的拉里金叉RSI策略RSIndex-and-Moving-Average-
    Combination-Strategy.md). Pine ``ma200 = sma(close,120)``; long when
    ``close > ma200 and rsi < 10 and rsi > 1``, short when ``close < ma200 and
    rsi > 90 and rsi < 98``; close long on ``close > ma5 and close < ma3``,
    close short on ``close < ma5 and close > ma2``. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-21: exits no longer blocked by pending entry orders.
    """

    def __init__(self, config: ConnorsRsi2Ma120FlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._ma_trend = SimpleMovingAverage(int(config.trend_ma_period))
        self._ma_fast = SimpleMovingAverage(int(config.fast_ma_period))
        self._ma_mid = SimpleMovingAverage(int(config.mid_ma_period))
        self._ma_slow = SimpleMovingAverage(int(config.slow_ma_period))
        self._pending_target = 0
        self._sizing_blocked_target = 0
        self._exit_pending = False
        self._reversal_closing = False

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
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if signals is not None:
            enter_long, enter_short, close_long, close_short = signals
            if (close_long and is_long) or (close_short and is_short):
                self._exit_pending = True
                self._pending_target = 0
            elif not self._exit_pending:
                if enter_long:
                    if self._sizing_blocked_target != 1:
                        self._sizing_blocked_target = 0
                        self._pending_target = 1
                elif enter_short:
                    if self._sizing_blocked_target != -1:
                        self._sizing_blocked_target = 0
                        self._pending_target = -1
                else:
                    self._sizing_blocked_target = 0
        if self._exit_pending:
            if not (is_long or is_short) and not self._pending_orders():
                self._exit_pending = False
                return
            self._rebalance(0, close)
            return
        if self._pending_target:
            self._rebalance(self._pending_target, close)

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
        """反手先撤冲突开仓、平旧仓，确认真实空仓后才按最新目标开仓。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            conflict = side is None or order.side != side or (desired == 1 and is_short) or (desired == -1 and is_long)
            if conflict and not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if desired == 0:
            if (is_long or is_short) and not pending:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            if self._reversal_closing:
                # 最新目标恢复当前方向时撤销本策略发起的反手平仓。
                for order in pending:
                    if order.is_reduce_only and not order.is_pending_cancel:
                        self.cancel_order(order)
                if pending:
                    return
                self._reversal_closing = False
            self._pending_target = 0
            return
        if pending:
            return
        if is_long or is_short:
            self._reversal_closing = True
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._reversal_closing = False
        if not self._enter(side, price):
            # 共享 sizing 已返回确定性拒绝；同一信号不得逐根自动重试。
            self._sizing_blocked_target = desired
            self._pending_target = 0

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        rsi = self._rsi.update(close)
        self._ma_trend.update_raw(close)
        self._ma_fast.update_raw(close)
        self._ma_mid.update_raw(close)
        self._ma_slow.update_raw(close)
        if rsi is None or not self._ma_trend.initialized:
            return None
        if not all(
            indicator.initialized
            for indicator in (self._ma_fast, self._ma_mid, self._ma_slow)
        ):
            return None

        ma_trend = self._ma_trend.value
        ma_fast = self._ma_fast.value
        ma_mid = self._ma_mid.value
        ma_slow = self._ma_slow.value
        enter_long = (
            close > ma_trend
            and rsi < float(self.config.rsi_oversold)
            and rsi > float(self.config.rsi_oversold_floor)
        )
        enter_short = (
            close < ma_trend
            and rsi > float(self.config.rsi_overbought)
            and rsi < float(self.config.rsi_overbought_cap)
        )
        close_long = close > ma_fast and close < ma_mid
        close_short = close < ma_fast and close > ma_slow
        if not trade:
            return (False, False, False, False)
        return enter_long, enter_short, close_long, close_short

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
        """按当前权益和实际未平仓、未成交开仓预留计算 V3 开仓量。"""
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
                strategy_slug="connors-rsi2-ma120-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="connors-rsi2-ma120-flip", instrument_id=str(self.config.instrument_id),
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
        self._rsi = _WilderRsi(int(self.config.rsi_period))
        self._ma_trend.reset()
        self._ma_fast.reset()
        self._ma_mid.reset()
        self._ma_slow.reset()
        self._pending_target = 0
        self._sizing_blocked_target = 0
        self._exit_pending = False
        self._reversal_closing = False
