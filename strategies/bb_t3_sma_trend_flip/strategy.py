from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
            return value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class T3State:
    """Pine v4 six-stage Tillson T3 (b=0.7)."""

    def __init__(self, period: int, factor: float = 0.7) -> None:
        self._emas = [PineEma(period) for _ in range(6)]
        self._updates = 0
        self.factor = factor
        b3 = factor
        self._c1 = -(b3**3)
        self._c2 = 3.0 * b3**2 + 3.0 * b3**3
        self._c3 = -6.0 * b3**2 - 3.0 * b3 - 3.0 * b3**3
        self._c4 = 1.0 + 3.0 * b3 + b3**3 + 3.0 * b3**2

    @property
    def initialized(self) -> bool:
        return self._updates >= self._emas[0].period * 6

    def update(self, close: float) -> float | None:
        values: list[float] = []
        current = close
        for ema in self._emas:
            current = ema.update(current)
            values.append(current)
        self._updates += 1
        if not self.initialized:
            return None
        return (
            self._c1 * values[5]
            + self._c2 * values[4]
            + self._c3 * values[3]
            + self._c4 * values[2]
        )

    def reset(self) -> None:
        for ema in self._emas:
            ema.reset()
        self._updates = 0


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbT3SmaTrendFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 3
    bb_mult: PositiveFloat = 2.5
    fast_t3_length: PositiveInt = 8
    slow_t3_length: PositiveInt = 33
    warmup_days: PositiveInt = 90


class BbT3SmaTrendFlip(Strategy):
    """T3 Bollinger basis with SMA cross and T3 trend filter flip.

    FMZ index 5659 (震荡突破布林带T3均线策略Bollinger-Band-T3-Moving-Average-Strategy.md).
    Long when SMA(length) crosses above T3 basis with fast T3 above slow T3; close on upper
    BB cross, SMA cross down, or close cross under basis. Short symmetric. Pine optional
    stop entry at bar extreme omitted in bar-only port.     Source ``period: 10m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 10m); lengths
    scaled ×10/60 to preserve Pine lookback (20/50/200 → 3/8/33). Review 2026-08-21.
    """

    def __init__(self, config: BbT3SmaTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        dev_len = max(1, length // 10)
        self._basis_t3 = T3State(length)
        self._dev_t3 = T3State(dev_len)
        self._fast_t3 = T3State(int(config.fast_t3_length))
        self._slow_t3 = T3State(int(config.slow_t3_length))
        self._sma = SimpleMovingAverage(length)
        self._dev_vals: deque[float] = deque(maxlen=length)
        self._prev_close: float | None = None
        self._prev_basis: float | None = None
        self._prev_sma: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None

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
        if signals is None or self._has_pending():
            return
        enter_long, enter_short, close_long, close_short = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if close_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if enter_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif enter_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._sma.update_raw(close)
        basis = self._basis_t3.update(close)
        dev_basis = self._dev_t3.update(close)
        fast = self._fast_t3.update(close)
        slow = self._slow_t3.update(close)

        if (
            basis is None
            or dev_basis is None
            or fast is None
            or slow is None
            or not self._sma.initialized
        ):
            self._store_prev(close, basis, None, None, None)
            return None

        self._dev_vals.append(dev_basis)
        if len(self._dev_vals) < int(self.config.length):
            self._store_prev(close, basis, float(self._sma.value), None, None)
            return None

        mean_dev = sum(self._dev_vals) / len(self._dev_vals)
        variance = sum((x - mean_dev) ** 2 for x in self._dev_vals) / len(self._dev_vals)
        dev = float(self.config.bb_mult) * sqrt(variance)
        upper = basis + dev
        lower = basis - dev
        sma_val = float(self._sma.value)

        enter_long = enter_short = close_long = close_short = False
        if (
            trade
            and self._prev_close is not None
            and self._prev_basis is not None
            and self._prev_sma is not None
            and self._prev_upper is not None
            and self._prev_lower is not None
        ):
            trend_up = fast > slow
            trend_down = fast < slow
            cross_up = _crossed_over(self._prev_sma, self._prev_basis, sma_val, basis)
            cross_down = _crossed_under(self._prev_sma, self._prev_basis, sma_val, basis)
            boll_bounce = _crossed_over(self._prev_close, self._prev_upper, close, upper)
            boll_reject = _crossed_under(self._prev_close, self._prev_lower, close, lower)
            under_basis = _crossed_under(self._prev_close, self._prev_basis, close, basis)
            over_basis = _crossed_over(self._prev_close, self._prev_basis, close, basis)
            enter_long = trend_up and cross_up
            enter_short = trend_down and cross_down
            close_long = boll_bounce or cross_down or under_basis
            close_short = boll_reject or cross_up or over_basis

        self._store_prev(close, basis, sma_val, upper, lower)
        if not trade:
            return None
        return enter_long, enter_short, close_long, close_short

    def _store_prev(
        self,
        close: float,
        basis: float | None,
        sma_val: float | None,
        upper: float | None,
        lower: float | None,
    ) -> None:
        self._prev_close = close
        if basis is not None:
            self._prev_basis = basis
        if sma_val is not None:
            self._prev_sma = sma_val
        if upper is not None:
            self._prev_upper = upper
        if lower is not None:
            self._prev_lower = lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-t3-sma-trend-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-t3-sma-trend-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._basis_t3.reset()
        self._dev_t3.reset()
        self._fast_t3.reset()
        self._slow_t3.reset()
        self._sma.reset()
        self._dev_vals.clear()
        self._prev_close = None
        self._prev_basis = None
        self._prev_sma = None
        self._prev_upper = None
        self._prev_lower = None
