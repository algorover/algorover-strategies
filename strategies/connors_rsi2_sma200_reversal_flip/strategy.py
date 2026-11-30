from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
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


class ConnorsRsi2Sma200ReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    ma_length: PositiveInt = 200
    exit_ma_length: PositiveInt = 5
    overbought: PositiveFloat = 95.0
    oversold: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class ConnorsRsi2Sma200ReversalFlip(Strategy):
    """Connors RSI(2) reversal vs SMA200 with SMA5 exit and percent stop.

    FMZ index 4553 (康纳双均线RSI反转交易策略Connors-Dual-Moving-Average-RSI-Reversal-Trading-Strategy.md).
    Executable Pine: long when ``rsi(2) < 5`` and ``close > sma(200)``; short when
    ``rsi(2) > 95`` and ``close < sma(200)``. Close long when ``close > sma(5)`` or
    ``close >= avg * (1 - 3/100)``; close short when ``close < sma(5)`` or
    ``close <= avg * (1 + 3/100)`` — the stop comparisons are the Pine literals
    (inverted vs the article's "3% stop" wording). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``order_fraction`` replaces unspecified Pine qty under the V3 managed cap.
    """

    def __init__(self, config: ConnorsRsi2Sma200ReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._trend_ma = SimpleMovingAverage(int(config.ma_length))
        self._exit_ma = SimpleMovingAverage(int(config.exit_ma_length))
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
        ready = self._advance(bar, trade=True)
        if not ready and not (self._pending_target or self._exit_pending):
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if ready:
            rsi_val = float(self._rsi.value)
            trend = float(self._trend_ma.value)
            exit_ma = float(self._exit_ma.value)
            avg = self._avg_entry()
            sl = float(self.config.stop_loss_pct) / 100.0
            exit_long = is_long and avg is not None and (close > exit_ma or close >= avg * (1.0 - sl))
            exit_short = is_short and avg is not None and (close < exit_ma or close <= avg * (1.0 + sl))
            if exit_long or exit_short:
                self._exit_pending = True
                self._pending_target = 0
            elif not self._exit_pending:
                if rsi_val < float(self.config.oversold) and close > trend:
                    if self._sizing_blocked_target != 1:
                        self._sizing_blocked_target = 0
                        self._pending_target = 1
                elif rsi_val > float(self.config.overbought) and close < trend:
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
        elif self._pending_target:
            self._rebalance(self._pending_target, close)

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
        """保护退出优先；反手先等待真实平仓，再对最新目标开仓。"""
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

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._trend_ma.update_raw(close)
        self._exit_ma.update_raw(close)
        self._rsi.update_raw(close)
        ready = self._rsi.initialized and self._trend_ma.initialized and self._exit_ma.initialized
        if not trade:
            return ready
        return ready

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug="connors-rsi2-sma200-reversal-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="connors-rsi2-sma200-reversal-flip", instrument_id=str(self.config.instrument_id),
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
        self._rsi.reset()
        self._trend_ma.reset()
        self._exit_ma.reset()
        self._pending_target = 0
        self._sizing_blocked_target = 0
        self._exit_pending = False
        self._reversal_closing = False
