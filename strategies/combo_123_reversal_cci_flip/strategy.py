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
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and equal length")
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def cci_value(high: float, low: float, close: float, window: tuple[float, ...]) -> float | None:
    if len(window) < 10:
        return None
    typical = (high + low + close) / 3.0
    values = list(window)
    mean_tp = sum(values) / len(values)
    mean_dev = sum(abs(v - mean_tp) for v in values) / len(values)
    if mean_dev == 0.0:
        return 0.0
    return (typical - mean_tp) / (0.015 * mean_dev)


def cci_combo_state(
    cci_history: tuple[float, ...],
    *,
    fast_ma: int,
    slow_ma: int,
    previous: int,
) -> int:
    if len(cci_history) < slow_ma:
        return previous
    tail = cci_history[-slow_ma:]
    fast = sum(tail[-fast_ma:]) / fast_ma
    slow = sum(tail) / slow_ma
    if slow < fast:
        return 1
    if slow > fast:
        return -1
    return previous


class Combo123ReversalCciFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 42
    stochastic_k_smoothing: PositiveInt = 3
    stochastic_d_period: PositiveInt = 9
    stochastic_level: PositiveFloat = 50.0
    cci_length: PositiveInt = 10
    cci_fast_ma: PositiveInt = 30
    cci_slow_ma: PositiveInt = 60
    trade_reverse: bool = False
    warmup_days: PositiveInt = 90


class Combo123ReversalCciFlip(Strategy):
    """123 reversal stochastic combo with CCI SMA filter.

    FMZ index 3936 (Dual-Indicator-Reversal-Trading-Strategy.md). Pine combo
    requires both 123 reversal and CCI legs to agree; flat when they disagree.
    Source ``period: 3h`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``;
    bar-count lengths scaled ×3 (3h/1h). Review 2026-08-18: stochastic uses
    last ``stochastic_period`` bars only.
    """

    def __init__(self, config: Combo123ReversalCciFlipConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        history = max(
            int(config.stochastic_period),
            int(config.cci_slow_ma) + int(config.cci_length) + 2,
            3,
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._tp_window: deque[float] = deque(maxlen=int(config.cci_length))
        self._cci_values: deque[float] = deque(maxlen=int(config.cci_slow_ma) + 4)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._reversal_pos = 0
        self._cci_pos = 0
        self._desired = 0
        self._pending_target: int | None = None
        self._sizing_rejected_target: int | None = None
        self._sizing_rejected_code: str | None = None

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._tp_window.append((high + low + close) / 3.0)

        if len(self._closes) < 3 or len(self._highs) < self.config.stochastic_period:
            return None

        period = int(self.config.stochastic_period)
        highs_window = tuple(list(self._highs)[-period:])
        lows_window = tuple(list(self._lows)[-period:])
        raw = stochastic_value(close, highs_window, lows_window)
        if raw is not None:
            self._raw_stoch.append(raw)
        if not self._raw_stoch:
            return None

        fast_val = sum(self._raw_stoch) / len(self._raw_stoch)
        self._fast_stoch.append(fast_val)
        if len(self._fast_stoch) < self.config.stochastic_d_period:
            return None

        slow = sum(self._fast_stoch) / len(self._fast_stoch)
        closes3 = (self._closes[-3], self._closes[-2], self._closes[-1])
        self._reversal_pos = reversal123_state(
            closes3,
            fast=fast_val,
            slow=slow,
            level=float(self.config.stochastic_level),
            previous=self._reversal_pos,
        )

        cci = cci_value(high, low, close, tuple(self._tp_window))
        if cci is not None:
            self._cci_values.append(cci)
        if len(self._cci_values) < self.config.cci_slow_ma:
            return None

        self._cci_pos = cci_combo_state(
            tuple(self._cci_values),
            fast_ma=int(self.config.cci_fast_ma),
            slow_ma=int(self.config.cci_slow_ma),
            previous=self._cci_pos,
        )

        combined = 0
        if self._reversal_pos == 1 and self._cci_pos == 1:
            combined = 1
        elif self._reversal_pos == -1 and self._cci_pos == -1:
            combined = -1

        if self.config.trade_reverse and combined != 0:
            combined = -combined

        self._apply_target(combined, close, trade)
        return combined

    def _apply_target(self, signal: int, close: float, trade: bool) -> None:
        if signal != self._sizing_rejected_target:
            self._sizing_rejected_target = None
            self._sizing_rejected_code = None
        if not trade:
            self._desired = signal
            return
        # 最新 K 线目标覆盖旧反手；归零时必须清除尚未完成的开仓意图。
        self._pending_target = signal if signal != 0 else None
        if self._cancel_conflicting_orders(signal):
            return
        # 确定性 sizing 拒绝需纠正输入；同一目标的后续 K 线不能自动重试。
        # 若真实仓位尚存，仍让调仓执行 reduce-only 退出或持仓收敛。
        if self._sizing_rejected_target == signal and not (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        ):
            return
        if self._rebalance(signal, close):
            self._desired = signal
            self._pending_target = None

    def _rebalance(self, desired: int, close: float) -> bool:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return True

        if desired == 1:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                return False
            if not is_long:
                return self._enter(OrderSide.BUY, close)
            return True
        elif desired == -1:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                return False
            if not is_short:
                return self._enter(OrderSide.SELL, close)
            return True
        return True

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _cancel_conflicting_orders(self, desired: int) -> bool:
        """撤销过期增仓单；任何未完成订单均需等待成交或撤单确认。"""
        trade_id = self.config.instrument_id
        has_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*orders, *inflight)}.values())
        for order in pending:
            if order.is_reduce_only:
                continue
            stale = side is None or order.side != side or has_position
            if stale and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)
        return bool(pending)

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
            emit_order_sizing_rejection(strategy_slug="combo-123-reversal-cci-flip", error=exc, instrument_id=str(self.config.instrument_id))
            self._sizing_rejected_target = self._pending_target
            self._sizing_rejected_code = exc.code
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-cci-flip",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._desired = 0
        self._pending_target = None
        self._sizing_rejected_target = None
        self._sizing_rejected_code = None
