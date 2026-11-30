from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def combo_position_signal(reversal_state: int, dti_state: int, reverse: bool = False) -> int:
    """Return the executable PineScript position signal for the two state indicators."""
    signal = reversal_state if reversal_state == dti_state else 0
    return -signal if reverse else signal


def fmz_action(signal: int, position: str) -> str | None:
    """Translate the PineScript target signal into one net-position action."""
    if signal == 1:
        if position == "SHORT":
            return "REVERSE_LONG"
        if position == "FLAT":
            return "ENTER_LONG"
        return None
    if signal == -1:
        if position == "LONG":
            return "REVERSE_SHORT"
        if position == "FLAT":
            return "ENTER_SHORT"
        return None
    if position != "FLAT":
        return "EXIT"
    return None


class _Sma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        self.values.append(value)
        self.value = sum(self.values) / self.period if len(self.values) == self.period else None
        return self.value

    def reset(self) -> None:
        self.values.clear()
        self.value = None


class _Ema:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self.alpha = 2.0 / (period + 1.0)

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _ComboIndicators:
    """Maintain the persistent reversal and DTI states used by the source strategy."""

    def __init__(
        self,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        dti_r: int,
        dti_s: int,
        dti_u: int,
        oversold: float,
        overbought: float,
    ) -> None:
        self.length = length
        self.level = level
        self.oversold = oversold
        self.overbought = overbought
        self.highs: deque[float] = deque(maxlen=length)
        self.lows: deque[float] = deque(maxlen=length)
        self.closes: deque[float] = deque(maxlen=3)
        self.fast_k = _Sma(k_smoothing)
        self.slow_k = _Sma(d_length)
        self.price_ema_1 = _Ema(dti_r)
        self.price_ema_2 = _Ema(dti_s)
        self.price_ema_3 = _Ema(dti_u)
        self.abs_ema_1 = _Ema(dti_r)
        self.abs_ema_2 = _Ema(dti_s)
        self.abs_ema_3 = _Ema(dti_u)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.reversal_state = 0
        self.dti_state = 0

    def update(self, high: float, low: float, close: float) -> tuple[int, int]:
        """Update both indicators and return their persistent direction states."""
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        stochastic: float | None = None
        if len(self.highs) == self.length:
            lowest = min(self.lows)
            spread = max(self.highs) - lowest
            stochastic = 100.0 * (close - lowest) / spread if spread != 0.0 else 0.0
        fast = self.fast_k.update(stochastic)
        slow = self.slow_k.update(fast)
        if len(self.closes) == 3 and fast is not None and slow is not None:
            first, second, current = self.closes
            if first < second and current > second and fast < slow and fast > self.level:
                self.reversal_state = 1
            elif first > second and current < second and fast > slow and fast < self.level:
                self.reversal_state = -1

        if self.previous_high is not None and self.previous_low is not None:
            high_move = max(high - self.previous_high, 0.0)
            low_move = max(self.previous_low - low, 0.0)
            directional_price = high_move - low_move
            numerator = self.price_ema_3.update(
                self.price_ema_2.update(self.price_ema_1.update(directional_price)),
            )
            denominator = self.abs_ema_3.update(
                self.abs_ema_2.update(self.abs_ema_1.update(abs(directional_price))),
            )
            if numerator is not None and denominator is not None:
                dti = 100.0 * numerator / denominator if denominator != 0.0 else 0.0
                if dti > self.oversold:
                    self.dti_state = -1
                elif dti < self.overbought:
                    self.dti_state = 1

        self.previous_high = high
        self.previous_low = low
        return self.reversal_state, self.dti_state

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.fast_k.reset()
        self.slow_k.reset()
        self.price_ema_1.reset()
        self.price_ema_2.reset()
        self.price_ema_3.reset()
        self.abs_ema_1.reset()
        self.abs_ema_2.reset()
        self.abs_ema_3.reset()
        self.previous_high = None
        self.previous_low = None
        self.reversal_state = 0
        self.dti_state = 0


class ComboTrendTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 123 reversal and DTI combination strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    dti_r: PositiveInt = 14
    dti_s: PositiveInt = 10
    dti_u: PositiveInt = 5
    oversold: PositiveFloat = 45.0
    overbought: float = -45.0
    reverse: bool = False
    warmup_days: PositiveInt = 2


class ComboTrendTrackingStrategy(Strategy):
    """Bar-based migration of FMZ strategy 437377."""

    def __init__(self, config: ComboTrendTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.overbought >= 0.0:
            raise ValueError("Overbought threshold must be negative")
        if config.oversold <= config.overbought:
            raise ValueError("Oversold threshold must exceed overbought threshold")
        self.instrument: Instrument | None = None
        self.indicators = _ComboIndicators(
            config.length,
            config.k_smoothing,
            config.d_length,
            config.level,
            config.dti_r,
            config.dti_s,
            config.dti_u,
            config.oversold,
            config.overbought,
        )
        self._rejected_signal: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        reversal_state, dti_state = self.indicators.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not trade:
            return
        signal = combo_position_signal(reversal_state, dti_state, self.config.reverse)
        if signal != self._rejected_signal:
            self._rejected_signal = None
        self._rebalance(signal, bar.close.as_double())

    def _rebalance(self, signal: int, price: float) -> None:
        """按 FMZ 目标和真实持仓收敛：先撤冲突单，再平旧仓，最后开新仓。"""
        position = self._position()
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL if signal == -1 else None
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            opposite = (signal == 1 and position == "SHORT") or (signal == -1 and position == "LONG")
            if (side is None or order.side != side or opposite) and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        action = fmz_action(signal, position)
        if action == "ENTER_LONG":
            self._try_entry(1, OrderSide.BUY, price)
        elif action == "ENTER_SHORT":
            self._try_entry(-1, OrderSide.SELL, price)
        elif action == "REVERSE_LONG":
            # 反手只先发 reduce-only 平仓，确认真实 flat 后才计算新开仓量。
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "REVERSE_SHORT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "EXIT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_entry(self, signal: int, side: OrderSide, price: float) -> None:
        if self._rejected_signal == signal:
            return
        submitted = self._submit_entry(side, price)
        if submitted is False:
            # 确定性 sizing 拒绝只在信号变化后解除；暂时快照故障不锁方向。
            self._rejected_signal = signal

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _submit_entry(self, side: OrderSide, price: float) -> bool | None:
        try:
            quantity = self._qty(price)
        except RuntimeError:
            # Runtime 快照暂不可用时不开仓，下根 bar 继续按真实状态检查。
            return None
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _qty(self, price: float):
        """先用当前权益与持仓/预留敞口审计，再校验取整后的最小订单。"""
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
                strategy_slug="combo-trend-tracking-strategy", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-trend-tracking-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicators.reset()
        self._rejected_signal = None
