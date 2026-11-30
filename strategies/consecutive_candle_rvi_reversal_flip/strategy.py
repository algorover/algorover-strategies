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
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


def _weighted_quartet(values: tuple[float, float, float, float]) -> float:
    v0, v1, v2, v3 = values
    return (v0 + 2.0 * v1 + 2.0 * v2 + v3) / 6.0


class _PineRvi:
    """Pine v4 RVI with signal smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._co: deque[float] = deque(maxlen=4)
        self._hl: deque[float] = deque(maxlen=4)
        self._value1: deque[float] = deque(maxlen=period)
        self._value2: deque[float] = deque(maxlen=period)
        self._rvi: deque[float] = deque(maxlen=4)
        self.rvi = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._value1) == self.period and len(self._rvi) == 4

    def update(self, open_: float, high: float, low: float, close: float) -> tuple[float, float] | None:
        self._co.append(close - open_)
        self._hl.append(high - low)
        if len(self._co) < 4:
            return None
        co_window = tuple(self._co)
        hl_window = tuple(self._hl)
        self._value1.append(_weighted_quartet(co_window))
        self._value2.append(_weighted_quartet(hl_window))
        if len(self._value1) < self.period:
            return None
        denom = sum(self._value2)
        self.rvi = sum(self._value1) / denom if denom != 0.0 else 0.0
        self._rvi.append(self.rvi)
        if len(self._rvi) < 4:
            return None
        self.signal = _weighted_quartet(tuple(self._rvi))
        return self.rvi, self.signal

    def reset(self) -> None:
        self._co.clear()
        self._hl.clear()
        self._value1.clear()
        self._value2.clear()
        self._rvi.clear()
        self.rvi = 0.0
        self.signal = 0.0


class ConsecutiveCandleRviReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    min_body_pct: PositiveFloat = 0.000065
    rvi_period: PositiveInt = 55
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class ConsecutiveCandleRviReversalFlip(Strategy):
    """Two same-color bodies plus RVI divergence entries with RVI cross exits.

    FMZ index 5505 (连续阳线短期反转策略Consecutive-Candlestick-Reversal-Strategy.md).
    Long after two consecutive bear bars with ``RVIsig > RVI``; short after two
    consecutive bull bars with ``RVIsig < RVI``; exit on RVI/signal cross. Pine
    ``min_body_height`` mintick filter converted to ``min_body_pct`` for perps.
    Source ``period: 3d`` → ``3-DAY-LAST-EXTERNAL``.
    2026-08-21 review: min_body_pct rescaled from Pine 42×mintick (~0.0065% at BTC).
    """

    def __init__(self, config: ConsecutiveCandleRviReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rvi = _PineRvi(int(config.rvi_period))
        self._opens: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self._blocked_entry = 0
        self._protective_closing = False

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        desired = 1 if signals["long_entry"] else -1 if signals["short_entry"] else 0
        if desired != self._blocked_entry:
            self._blocked_entry = 0
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._protective_closing:
            # 拒绝或取消后的旧仓仍须保持停开仓，真实 flat 后才解除。
            if is_long or is_short or self._has_pending():
                return
            self._protective_closing = False
        if self._has_pending():
            return
        if signals["exit_long"] and is_long:
            self._protective_closing = True
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signals["exit_short"] and is_short:
            self._protective_closing = True
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long or is_short:
            return
        if desired and desired != self._blocked_entry:
            # 无论受管拒绝还是已提交后被 venue 拒绝，同一信号只尝试一次。
            self._enter(OrderSide.BUY if desired == 1 else OrderSide.SELL, close)
            self._blocked_entry = desired

    def _body_ok(self, open_: float, close: float) -> bool:
        body = abs(open_ - close)
        min_body = close * float(self.config.min_body_pct)
        return body >= min_body

    def _advance(self, bar: Bar, *, trade: bool):
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        rvi_pair = self._rvi.update(open_, high, low, close)
        self._opens.append(open_)
        self._closes.append(close)
        if rvi_pair is None or len(self._opens) < 2:
            return None
        rvi, signal = rvi_pair
        prior_open, current_open = self._opens[0], self._opens[1]
        prior_close, current_close = self._closes[0], self._closes[1]
        prior_bear = prior_close < prior_open
        current_bear = current_close < current_open
        prior_bull = prior_close > prior_open
        current_bull = current_close > current_open
        long_entry = (
            self._body_ok(prior_open, prior_close)
            and self._body_ok(current_open, current_close)
            and prior_bear
            and current_bear
            and signal > rvi
        )
        short_entry = (
            self._body_ok(prior_open, prior_close)
            and self._body_ok(current_open, current_close)
            and prior_bull
            and current_bull
            and signal < rvi
        )
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "exit_long": rvi > signal,
            "exit_short": rvi < signal,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))
        return True

    def _qty(self, price: float):
        """按 Runtime 当前权益、已成交及未成交开仓敞口裁剪订单。"""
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
                strategy_slug="consecutive-candle-rvi-reversal-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="consecutive-candle-rvi-reversal-flip", instrument_id=str(self.config.instrument_id),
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
        self._blocked_entry = 0
        self._protective_closing = False
        self._rvi.reset()
        self._opens.clear()
        self._closes.clear()
