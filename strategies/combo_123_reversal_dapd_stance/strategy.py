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


def dapd_state(
    high: float,
    low: float,
    prev_top: float,
    prev_bottom: float,
    previous: int,
) -> int:
    if high > prev_top:
        return 1
    if low < prev_bottom:
        return -1
    return previous


def combined_signal(reversal_state: int, dapd_state_value: int, *, reverse: bool) -> int:
    signal = reversal_state if reversal_state == dapd_state_value else 0
    return -signal if reverse and signal != 0 else signal


class Combo123ReversalDapdStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 2
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 1
    stochastic_level: PositiveFloat = 50.0
    dapd_length: PositiveInt = 4
    trade_reverse: bool = False
    warmup_days: PositiveInt = 7


class Combo123ReversalDapdStance(Strategy):
    """Combine sticky 123 reversal with DAPD breakout states.

    FMZ index 5375 (趋势反转动量复合策略Reversal-Momentum-Compound-Strategy.md).
    Trades only when both component states agree; closes on disagreement. Source
    ``period: 10m`` maps to ``1-HOUR-LAST-EXTERNAL`` (Binance no 10-MINUTE);
    Pine lengths 14/3/21 rescaled to 2/1/4 hourly bars.

    Changelog 2026-08-21: initial port.
    Changelog 2026-08-21 review: 10m→1h rescale 14/3/21→2/1/4; update DAPD
    and 123 states independently so sticky legs are not frozen until both warm.
    """

    def __init__(self, config: Combo123ReversalDapdStanceConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.stochastic_period), int(config.dapd_length), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._previous_top: float | None = None
        self._previous_bottom: float | None = None
        self._reversal_state = 0
        self._dapd_state = 0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        stochastic_period = int(self.config.stochastic_period)
        dapd_length = int(self.config.dapd_length)

        if len(self._highs) >= stochastic_period and len(self._closes) >= 3:
            raw = stochastic_value(
                close,
                tuple(list(self._highs)[-stochastic_period:]),
                tuple(list(self._lows)[-stochastic_period:]),
            )
            if raw is not None:
                self._raw_stoch.append(raw)
            if len(self._raw_stoch) >= int(self.config.stochastic_k_smoothing):
                fast = sum(self._raw_stoch) / len(self._raw_stoch)
                self._fast_stoch.append(fast)
                if len(self._fast_stoch) >= int(self.config.stochastic_d_period):
                    slow = sum(self._fast_stoch) / len(self._fast_stoch)
                    self._reversal_state = reversal123_state(
                        (self._closes[-3], self._closes[-2], self._closes[-1]),
                        fast=fast,
                        slow=slow,
                        level=float(self.config.stochastic_level),
                        previous=self._reversal_state,
                    )

        if len(self._highs) >= dapd_length:
            high_sma = sum(list(self._highs)[-dapd_length:]) / dapd_length
            low_sma = sum(list(self._lows)[-dapd_length:]) / dapd_length
            n_dapd = high_sma - low_sma
            n_top = high + n_dapd
            n_bottom = low - n_dapd
            if self._previous_top is not None and self._previous_bottom is not None:
                self._dapd_state = dapd_state(
                    high,
                    low,
                    self._previous_top,
                    self._previous_bottom,
                    self._dapd_state,
                )
            self._previous_top = n_top
            self._previous_bottom = n_bottom

        desired = combined_signal(
            self._reversal_state,
            self._dapd_state,
            reverse=self.config.trade_reverse,
        )
        if not trade:
            self._desired = desired
            return desired
        self._apply_target(desired, close)
        return desired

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
                strategy_slug="combo-123-reversal-dapd-stance",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-dapd-stance",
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
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._previous_top = None
        self._previous_bottom = None
        self._reversal_state = 0
        self._dapd_state = 0
        self._desired = 0
        self._pending_target = None
        self._sizing_rejected_target = None
