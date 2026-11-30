from __future__ import annotations

from collections import deque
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


class Combo123ReversalEcoFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    eco_fast_length: PositiveInt = 32
    eco_slow_length: PositiveInt = 12
    trade_reverse: bool = False
    warmup_days: PositiveInt = 90


class Combo123ReversalEcoFlip(Strategy):
    """123 reversal stochastic combo with ECO momentum filter.

    FMZ index 4657 (搏浪者策略Surf-Rider-Strategy.md). HPotter combo requires
    both 123 reversal and Ergodic Candlestick Oscillator legs to agree; flat when
    they disagree. Source ``basePeriod: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: Combo123ReversalEcoFlipConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        history = max(int(config.stochastic_period), int(config.eco_fast_length) * 2 + 4, 3)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._opens: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._body_ema = ExponentialMovingAverage(int(config.eco_fast_length))
        self._range_ema = ExponentialMovingAverage(int(config.eco_fast_length))
        self._body_smooth = ExponentialMovingAverage(int(config.eco_slow_length))
        self._range_smooth = ExponentialMovingAverage(int(config.eco_slow_length))
        self._reversal_pos = 0
        self._eco_pos = 0
        self._desired = 0
        self._pending_target: int | None = None
        self._sizing_rejected_target: int | None = None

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
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._opens.append(open_)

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

        body = close - open_
        bar_range = high - low
        self._body_ema.update_raw(body)
        self._range_ema.update_raw(bar_range)
        if not (self._body_ema.initialized and self._range_ema.initialized):
            return None
        self._body_smooth.update_raw(float(self._body_ema.value))
        self._range_smooth.update_raw(float(self._range_ema.value))
        if not (self._body_smooth.initialized and self._range_smooth.initialized):
            return None
        range_smooth = float(self._range_smooth.value)
        if range_smooth == 0.0:
            eco_score = 0.0
        else:
            eco_score = 100.0 * float(self._body_smooth.value) / range_smooth
        if eco_score > 0.0:
            self._eco_pos = 1
        elif eco_score <= 0.0:
            self._eco_pos = -1

        combined = 0
        if self._reversal_pos == 1 and self._eco_pos == 1:
            combined = 1
        elif self._reversal_pos == -1 and self._eco_pos == -1:
            combined = -1

        if self.config.trade_reverse and combined != 0:
            combined = -combined

        if not trade:
            self._desired = combined
            return combined
        self._apply_target(combined, close)
        return combined

    def _apply_target(self, desired: int, close: float) -> None:
        # sizing 确定性拒绝需修正输入；异步委托结束后仍按真实持仓收敛。
        target = desired
        if target != self._sizing_rejected_target:
            self._sizing_rejected_target = None
        cancel_requested = self._cancel_stale_entries(target)
        if cancel_requested or self._has_pending():
            self._pending_target = target
            return
        if (target == self._sizing_rejected_target and target != 0
                and not self.portfolio.is_net_long(self.config.instrument_id)
                and not self.portfolio.is_net_short(self.config.instrument_id)):
            self._pending_target = None
            return
        if not self._rebalance(target, close):
            self._pending_target = None if target == self._sizing_rejected_target else target
            return
        self._desired = target
        self._pending_target = None

    def _rebalance(self, desired: int, close: float) -> bool:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False
            return True
        if desired == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return False
            if not is_long:
                return self._enter(OrderSide.BUY, close)
            return True
        if desired == -1:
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

    def _cancel_stale_entries(self, target: int) -> bool:
        """按最新目标撤过期开仓单；平仓单继续等待其异步结果。"""
        instrument_id = self.config.instrument_id
        target_side = OrderSide.BUY if target == 1 else OrderSide.SELL if target == -1 else None
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        cancel_requested = False
        seen_orders: set[int] = set()
        for order in [*open_orders, *inflight]:
            if id(order) in seen_orders:
                continue
            seen_orders.add(id(order))
            if order.is_reduce_only:
                continue
            stale = (target_side is None or order.side != target_side
                     or (target == 1 and is_short) or (target == -1 and is_long)
                     or (target == 1 and is_long) or (target == -1 and is_short))
            if stale and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)
                cancel_requested = True
        return cancel_requested

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            # 仅 sizing 拒绝封锁当前目标，不影响 reduce-only 退出和异步拒单收敛。
            self._sizing_rejected_target = 1 if side == OrderSide.BUY else -1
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
            emit_order_sizing_rejection(
                strategy_slug="combo-123-reversal-eco-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-eco-flip",
            instrument_id=str(self.config.instrument_id),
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._opens.clear()
        self._desired = 0
        self._pending_target = None
        self._sizing_rejected_target = None
