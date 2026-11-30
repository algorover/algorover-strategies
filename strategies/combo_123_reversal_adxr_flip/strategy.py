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


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, value: float) -> float | None:
        if not self._ready:
            self._pending.append(value)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _AdxTracker:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None

        assert self._prev_low is not None
        assert self._prev_close is not None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        tr_r = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if tr_r is None or plus_r is None or minus_r is None or tr_r == 0.0:
            return None

        plus_di = 100.0 * plus_r / tr_r
        minus_di = 100.0 * minus_r / tr_r
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx
            self.initialized = True
            return adx
        return None

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.adx = 0.0
        self.initialized = False


def adxr_state(
    adx_history: tuple[float, ...],
    *,
    adxr_lag: int,
    signal_low: float,
    signal_high: float,
    previous: int,
) -> int:
    if len(adx_history) <= adxr_lag:
        return previous
    current = adx_history[-1]
    lagged = adx_history[-1 - adxr_lag]
    adxr = (current + lagged) * 0.5
    if adxr < signal_low:
        return 1
    if adxr > signal_high:
        return -1
    return previous


class Combo123ReversalAdxrFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    adx_length: PositiveInt = 14
    adxr_lag: PositiveInt = 14
    adxr_signal_low: PositiveFloat = 13.0
    adxr_signal_high: PositiveFloat = 45.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 90


class Combo123ReversalAdxrFlip(Strategy):
    """123 reversal stochastic plus ADXR combo long/short flip.

    FMZ index 5088 (Momentum-Trend-Following-Oscillation-Strategy.md). Executable
    Pine is HPotter combo: ``Reversal123`` and ``ADXR`` must agree; flat when they
    disagree. Narrative MA/VP/BB sections are not in the Pine source. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: Combo123ReversalAdxrFlipConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        history = max(int(config.stochastic_period), int(config.adxr_lag) + int(config.adx_length) + 4, 3)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._adx_values: deque[float] = deque(maxlen=int(config.adxr_lag) + 4)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._adx = _AdxTracker(int(config.adx_length))
        self._reversal_pos = 0
        self._adxr_pos = 0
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

        adx = self._adx.update(high, low, close)
        if adx is not None:
            self._adx_values.append(adx)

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

        if len(self._adx_values) <= self.config.adxr_lag:
            return None

        self._adxr_pos = adxr_state(
            tuple(self._adx_values),
            adxr_lag=int(self.config.adxr_lag),
            signal_low=float(self.config.adxr_signal_low),
            signal_high=float(self.config.adxr_signal_high),
            previous=self._adxr_pos,
        )

        combined = 0
        if self._reversal_pos == 1 and self._adxr_pos == 1:
            combined = 1
        elif self._reversal_pos == -1 and self._adxr_pos == -1:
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
            emit_order_sizing_rejection(strategy_slug="combo-123-reversal-adxr-flip", error=exc, instrument_id=str(self.config.instrument_id))
            self._sizing_rejected_target = self._pending_target
            self._sizing_rejected_code = exc.code
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-adxr-flip",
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
        self._adx_values.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._adx.reset()
        self._reversal_pos = 0
        self._adxr_pos = 0
        self._desired = 0
        self._pending_target = None
        self._sizing_rejected_target = None
        self._sizing_rejected_code = None
