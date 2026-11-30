from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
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

from strategies.comprehensive_candlestick_pattern_flip.patterns import OhlcBar, detect_trade_direction


class ComprehensiveCandlestickPatternFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 0.015
    trend_sma_period: PositiveInt = 50
    body_ema_period: PositiveInt = 14
    pattern_type: str = "Both"
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class ComprehensiveCandlestickPatternFlip(Strategy):
    """TV all-candlestick-patterns long-short flip with SMA50 filter.

    FMZ index 4117 (Comprehensive-Strategy-of-Multiple-Candlestick-Patterns.md).
    Pine sets ``_tradeDirection`` on pattern hits with SMA50 trend filter, then
    ``strategy.entry`` long/short and bracket-like closes with ``stopLoss`` 1.5%.
    Source ``period: 1h`` with ``basePeriod: 15m`` — chart TF ``1-HOUR``.

    2026-08-18: tweezer patterns use previous-bar SMA50 uptrend like Pine
    ``C_UpTrend[1]``.
    """

    def __init__(self, config: ComprehensiveCandlestickPatternFlipConfig) -> None:
        super().__init__(config)
        if float(config.stop_loss_pct) < 1e-12:
            raise ValueError("stop_loss_pct must be >= 1e-12")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[OhlcBar] = deque(maxlen=6)
        self._sma = SimpleMovingAverage(int(config.trend_sma_period))
        self._body_ema = ExponentialMovingAverage(int(config.body_ema_period))
        self._entry_price: float | None = None
        self._pending_target = 0
        self._sizing_blocked_direction = 0
        self._exit_requested = False
        self._prev_close: float | None = None
        self._prev_sma: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._advance(bar=bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        # 被拒的同向形态不能每根 bar 重放；形态消退后才接受新事件。
        if ((self._sizing_blocked_direction == 1 and direction != "bullish")
                or (self._sizing_blocked_direction == -1 and direction != "bearish")):
            self._sizing_blocked_direction = 0
        if direction == "bullish" and self._sizing_blocked_direction != 1:
            self._pending_target = 1
        elif direction == "bearish" and self._sizing_blocked_direction != -1:
            self._pending_target = -1

        avg = self._entry_price
        if avg is not None:
            if is_long and ((close < open_px and close < avg * (1.0 - float(self.config.stop_loss_pct))) or close > avg):
                self._exit_requested = True
                if direction is None:
                    self._pending_target = 0
            elif is_short and ((close > open_px and close > avg * (1.0 + float(self.config.stop_loss_pct))) or close < avg):
                self._exit_requested = True
                if direction is None:
                    self._pending_target = 0
        pending = self._pending_orders()
        if self._exit_requested:
            for order in pending:
                if order.is_reduce_only:
                    continue
                if (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                    self.cancel_order(order)
            if pending:
                return
            if is_long or is_short:
                # 原入场参考价保留到真实 flat，平仓拒绝会在下一根 bar 重试。
                self.close_all_positions(trade_id, reduce_only=True)
                return
            self._entry_price = None
            self._exit_requested = False
            if not self._pending_target:
                return
        if self._pending_target:
            self._rebalance(self._pending_target, close)

    def _rebalance(self, desired: int, close: float) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        target_side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            stale = order.side != target_side or (desired == 1 and is_short) or (desired == -1 and is_long)
            if stale and (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            self._pending_target = 0
            return
        if is_long or is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._enter(target_side, close):
            self._entry_price = close
        else:
            self._pending_target = 0
            self._sizing_blocked_direction = desired

    def _pending_orders(self) -> list:
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _advance(self, *, bar: Bar, trade: bool) -> str | None:
        ohlc = OhlcBar(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        body = abs(ohlc.close - ohlc.open)
        self._body_ema.update_raw(body)
        self._sma.update_raw(ohlc.close)
        self._bars.append(ohlc)
        if not self._body_ema.initialized or not self._sma.initialized or len(self._bars) < 5:
            return None

        up_trend = ohlc.close > float(self._sma.value)
        down_trend = ohlc.close < float(self._sma.value)
        prev_up_trend = (
            self._prev_close is not None
            and self._prev_sma is not None
            and self._prev_close > self._prev_sma
        )
        direction = detect_trade_direction(
            list(self._bars),
            body_avg=float(self._body_ema.value),
            up_trend=up_trend,
            down_trend=down_trend,
            prev_up_trend=prev_up_trend,
            pattern_type=self.config.pattern_type,
        )
        self._prev_close = ohlc.close
        self._prev_sma = float(self._sma.value)
        if not trade:
            return None
        return direction

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _qty(self, price: float):
        """按当前权益、持仓和未完成开仓单预留计算受管开仓量。"""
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
        # 快照 RuntimeError 保留原异常路径；仅确定性 sizing 拒绝进入 correct_input 锁。
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="comprehensive-candlestick-pattern-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="comprehensive-candlestick-pattern-flip", instrument_id=str(self.config.instrument_id),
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
        self._bars.clear()
        self._entry_price = None
        self._pending_target = 0
        self._sizing_blocked_direction = 0
        self._exit_requested = False
        self._prev_close = None
        self._prev_sma = None
