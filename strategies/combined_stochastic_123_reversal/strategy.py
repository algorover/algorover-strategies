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
    """Return Pine-compatible stochastic K for a complete price window."""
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
    """Apply the source's sticky 123 reversal state transition."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def stochastic_state(
    fast: float,
    *,
    up_band: float,
    down_band: float,
    previous: int,
) -> int:
    """Apply the source's ordered threshold checks and sticky fallback."""
    if fast > up_band:
        return 1
    if fast < down_band:
        return -1
    return previous


def combined_signal(reversal: int, stochastic: int, trade_reverse: bool) -> int:
    """Return a directional signal only while both source legs agree."""
    signal = reversal if reversal == stochastic and reversal in (-1, 1) else 0
    return -signal if trade_reverse else signal


class CombinedStochastic123ReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    reversal_k_smoothing: PositiveInt = 1
    reversal_d_length: PositiveInt = 3
    reversal_level: PositiveFloat = 50.0
    stochastic_length: PositiveInt = 7
    stochastic_d_length: PositiveInt = 3
    stochastic_up_band: PositiveFloat = 20.0
    stochastic_down_band: PositiveFloat = 80.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 2


class CombinedStochastic123Reversal(Strategy):
    """FMZ 430269 dual Stochastic and 123 reversal strategy on hourly bars."""

    def __init__(self, config: CombinedStochastic123ReversalConfig) -> None:
        super().__init__(config)
        for name, value in (
            ("reversal_level", config.reversal_level),
            ("stochastic_up_band", config.stochastic_up_band),
            ("stochastic_down_band", config.stochastic_down_band),
        ):
            if value >= 100.0:
                raise ValueError(f"{name} must be less than 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.reversal_length), int(config.stochastic_length), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._reversal_raw: deque[float] = deque(maxlen=int(config.reversal_k_smoothing))
        self._reversal_fast: deque[float] = deque(maxlen=int(config.reversal_d_length))
        self._reversal_pos = 0
        self._stochastic_pos = 0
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
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(close)

        if len(self._closes) < max(int(self.config.reversal_length), 3):
            return None

        reversal_length = int(self.config.reversal_length)
        reversal_raw = stochastic_value(
            close,
            tuple(self._highs)[-reversal_length:],
            tuple(self._lows)[-reversal_length:],
        )
        if reversal_raw is None:
            return None
        self._reversal_raw.append(reversal_raw)
        if len(self._reversal_raw) < self.config.reversal_k_smoothing:
            return None
        reversal_fast = sum(self._reversal_raw) / len(self._reversal_raw)
        self._reversal_fast.append(reversal_fast)
        if len(self._reversal_fast) < self.config.reversal_d_length:
            return None
        reversal_slow = sum(self._reversal_fast) / len(self._reversal_fast)
        self._reversal_pos = reversal123_state(
            (self._closes[-3], self._closes[-2], self._closes[-1]),
            fast=reversal_fast,
            slow=reversal_slow,
            level=float(self.config.reversal_level),
            previous=self._reversal_pos,
        )

        stochastic_length = int(self.config.stochastic_length)
        stochastic_fast = stochastic_value(
            close,
            tuple(self._highs)[-stochastic_length:],
            tuple(self._lows)[-stochastic_length:],
        )
        if stochastic_fast is None:
            return None
        self._stochastic_pos = stochastic_state(
            stochastic_fast,
            up_band=float(self.config.stochastic_up_band),
            down_band=float(self.config.stochastic_down_band),
            previous=self._stochastic_pos,
        )
        desired = combined_signal(
            self._reversal_pos,
            self._stochastic_pos,
            self.config.trade_reverse,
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
        # 每根 K 线都以最新目标为准；归零会废弃尚未完成的反手。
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
        """撤销与最新目标冲突的开仓单，等待异步撤单确认后再调仓。"""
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
            emit_order_sizing_rejection(strategy_slug="combined-stochastic-123-reversal", error=exc, instrument_id=str(self.config.instrument_id))
            self._sizing_rejected_target = self._pending_target
            self._sizing_rejected_code = exc.code
            return None
        emit_order_sizing_approved(
            strategy_slug="combined-stochastic-123-reversal",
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
        self._reversal_raw.clear()
        self._reversal_fast.clear()
        self._reversal_pos = 0
        self._stochastic_pos = 0
        self._desired = 0
        self._pending_target = None
        self._sizing_rejected_target = None
        self._sizing_rejected_code = None
