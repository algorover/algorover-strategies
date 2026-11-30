from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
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


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class ComprehensiveMomentumEmaMacdRsiAtrFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 12
    ema_long_length: PositiveInt = 26
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class ComprehensiveMomentumEmaMacdRsiAtrFlip(Strategy):
    """EMA trend, MACD momentum and RSI band entries with symmetric ATR brackets.

    FMZ index 4281 (Multi-Indicator-Comprehensive-Momentum-Trading-Strategy.md).
    Long when short EMA above long EMA, MACD line above signal, RSI below overbought;
    short mirrored with RSI above oversold. Stop and take-profit at entry close ±
    ATR multiple. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: ComprehensiveMomentumEmaMacdRsiAtrFlipConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = _WilderAtr(int(config.atr_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_requested = False
        self._pending_target = 0
        self._sizing_blocked_direction = 0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        signals = self._advance(bar, trade=False)
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]

        # 原 ATR 保护价保留到真实空仓；拒单或撤单后的下一根 bar 会重试。
        if (is_long or is_short) and self._stop_price > 0.0:
            if is_long and (low <= self._stop_price or high >= self._take_profit_price):
                self._exit_requested = True
            elif is_short and (high >= self._stop_price or low <= self._take_profit_price):
                self._exit_requested = True
        if self._exit_requested:
            self._pending_target = 0
            for order in opening:
                if (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                    self.cancel_order(order)
            if pending:
                return
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                return
            self._clear_brackets()
            self._exit_requested = False
            return

        if signals is None:
            return
        long_sig, short_sig = signals
        # sizing 拒绝后同向持续信号不重试，需信号先消退或复位。
        if ((self._sizing_blocked_direction == 1 and not long_sig)
                or (self._sizing_blocked_direction == -1 and not short_sig)):
            self._sizing_blocked_direction = 0
        if long_sig and self._sizing_blocked_direction != 1:
            self._pending_target = 1
        elif short_sig and self._sizing_blocked_direction != -1:
            self._pending_target = -1
        desired = self._pending_target
        target_side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        for order in opening:
            stale = target_side is None or order.side != target_side or (desired == 1 and is_short) or (desired == -1 and is_long)
            if stale and (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if desired == 0:
            return
        if (desired == 1 and is_short) or (desired == -1 and is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            self._pending_target = 0
            return
        # 旧仓与旧退出单都消失后才清旧括号并建立新方向保护价。
        self._clear_brackets()
        atr_val = self._atr.value
        if atr_val is None:
            return
        mult = float(self.config.atr_multiplier)
        stop = close - mult * atr_val if desired == 1 else close + mult * atr_val
        target = close + mult * atr_val if desired == 1 else close - mult * atr_val
        if self._enter(target_side, close):
            self._stop_price = stop
            self._take_profit_price = target
        else:
            self._pending_target = 0
            self._sizing_blocked_direction = desired

    def _pending_orders(self) -> list:
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update(high, low, close)
        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi.initialized
            and self._atr.value is not None
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        rsi_val = float(self._rsi.value) * 100.0
        ema_short = float(self._ema_short.value)
        ema_long = float(self._ema_long.value)
        long_sig = (
            ema_short > ema_long
            and macd_line > signal_line
            and rsi_val < float(self.config.rsi_overbought)
        )
        short_sig = (
            ema_short < ema_long
            and macd_line < signal_line
            and rsi_val > float(self.config.rsi_oversold)
        )
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
                strategy_slug="comprehensive-momentum-ema-macd-rsi-atr-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="comprehensive-momentum-ema-macd-rsi-atr-flip", instrument_id=str(self.config.instrument_id),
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
        self._ema_short.reset()
        self._ema_long.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._clear_brackets()
        self._exit_requested = False
        self._pending_target = 0
        self._sizing_blocked_direction = 0
