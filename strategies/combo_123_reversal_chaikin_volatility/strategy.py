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
    """Return the Pine stochastic value for one complete lookback window."""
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
    """Preserve the sticky 123 reversal state used by the Pine function."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def chaikin_volatility_state(
    *,
    current_ema: float,
    prior_ema: float,
    trigger: float,
    previous: int,
) -> int:
    """Map the Chaikin EMA rate of change to its sticky directional state."""
    if prior_ema == 0.0:
        return previous
    rate_of_change = 100.0 * (current_ema - prior_ema) / prior_ema
    if rate_of_change < trigger:
        return 1
    if rate_of_change > trigger:
        return -1
    return previous


def combined_signal(reversal_state: int, volatility_state: int, *, reverse: bool) -> int:
    """Return agreement direction, or flat when the two legs disagree."""
    signal = reversal_state if reversal_state == volatility_state else 0
    return -signal if reverse and signal != 0 else signal


def _ema_next(previous: float | None, value: float, period: int) -> float:
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


class Combo123ReversalChaikinVolatilityConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    chaikin_ema_period: PositiveInt = 10
    chaikin_roc_period: PositiveInt = 12
    chaikin_trigger: float = 0.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 7


class Combo123ReversalChaikinVolatility(Strategy):
    """Combine sticky 123 reversal and Chaikin volatility states.

    This ports FMZ strategy 428968 on its source two-hour bars. Positions are
    held only while both component states agree and are closed on disagreement.
    """

    def __init__(self, config: Combo123ReversalChaikinVolatilityConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.stochastic_period), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._range_ema: float | None = None
        self._range_ema_history: deque[float] = deque(maxlen=int(config.chaikin_roc_period) + 1)
        self._reversal_state = 0
        self._volatility_state = 0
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

        self._range_ema = _ema_next(
            self._range_ema,
            high - low,
            int(self.config.chaikin_ema_period),
        )
        self._range_ema_history.append(self._range_ema)

        stochastic_period = int(self.config.stochastic_period)
        if len(self._highs) >= stochastic_period:
            raw = stochastic_value(
                close,
                tuple(list(self._highs)[-stochastic_period:]),
                tuple(list(self._lows)[-stochastic_period:]),
            )
            if raw is not None:
                self._raw_stoch.append(raw)

        if len(self._raw_stoch) < int(self.config.stochastic_k_smoothing):
            return None
        fast = sum(self._raw_stoch) / len(self._raw_stoch)
        self._fast_stoch.append(fast)
        if len(self._fast_stoch) < int(self.config.stochastic_d_period):
            return None
        if len(self._range_ema_history) < int(self.config.chaikin_roc_period) + 1:
            return None
        if len(self._closes) < 3:
            return None

        slow = sum(self._fast_stoch) / len(self._fast_stoch)
        self._reversal_state = reversal123_state(
            (self._closes[-3], self._closes[-2], self._closes[-1]),
            fast=fast,
            slow=slow,
            level=float(self.config.stochastic_level),
            previous=self._reversal_state,
        )
        self._volatility_state = chaikin_volatility_state(
            current_ema=self._range_ema_history[-1],
            prior_ema=self._range_ema_history[0],
            trigger=float(self.config.chaikin_trigger),
            previous=self._volatility_state,
        )
        desired = combined_signal(
            self._reversal_state,
            self._volatility_state,
            reverse=self.config.trade_reverse,
        )

        self._apply_target(desired, close, trade)
        return desired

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if desired == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False
            if not is_long:
                return self._enter(OrderSide.BUY, close)
            return True
        elif desired == -1:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False
            if not is_short:
                return self._enter(OrderSide.SELL, close)
            return True
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug="combo-123-reversal-chaikin-volatility", error=exc, instrument_id=str(self.config.instrument_id))
            self._sizing_rejected_target = self._pending_target
            self._sizing_rejected_code = exc.code
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-chaikin-volatility",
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
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._range_ema = None
        self._range_ema_history.clear()
        self._reversal_state = 0
        self._volatility_state = 0
        self._desired = 0
        self._pending_target = None
        self._sizing_rejected_target = None
        self._sizing_rejected_code = None
