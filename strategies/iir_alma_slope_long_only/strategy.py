from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _scale_length(resolution_minutes: int, base_length: int, chart_minutes: int) -> int:
    return round(base_length * resolution_minutes / chart_minutes)


def _alma(values: list[float], period: int, offset: float, sigma: float) -> float:
    window = values[-period:]
    center = offset * (period - 1)
    width = period / sigma
    weights = [
        math.exp(-((index - center) ** 2) / (2.0 * width * width))
        for index in range(period)
    ]
    weight_sum = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights, strict=True)) / weight_sum


class _IirFilter:
    """Pine ``iirma`` digital low-pass used in the FMZ MA-QuickE script."""

    def __init__(self, length: int) -> None:
        cf = 2.0 * math.tan(2.0 * math.pi * (1.0 / length) / 2.0)
        a0 = 8 + 8 * cf + 4 * cf**2 + cf**3
        a1 = -24 - 8 * cf + 4 * cf**2 + 3 * cf**3
        a2 = 24 - 8 * cf - 4 * cf**2 + 3 * cf**3
        a3 = -8 + 8 * cf - 4 * cf**2 + cf**3
        self.c = cf**3 / a0
        self.d0 = -a1 / a0
        self.d1 = -a2 / a0
        self.d2 = -a3 / a0
        self._src = [0.0, 0.0, 0.0, 0.0]
        self._out = [0.0, 0.0, 0.0, 0.0]
        self._count = 0
        self.value = 0.0

    def update(self, src: float) -> float:
        self._src = [src, self._src[0], self._src[1], self._src[2]]
        if self._count == 0:
            out = src
        else:
            s0, s1, s2, s3 = self._src
            o1, o2, o3 = self._out[1], self._out[2], self._out[3]
            out = (
                self.c * (s0 + s3)
                + 3.0 * self.c * (s1 + s2)
                + self.d0 * o1
                + self.d1 * o2
                + self.d2 * o3
            )
        self._out = [out, self._out[0], self._out[1], self._out[2]]
        self._count += 1
        self.value = out
        return out

    def reset(self) -> None:
        self._src = [0.0, 0.0, 0.0, 0.0]
        self._out = [0.0, 0.0, 0.0, 0.0]
        self._count = 0
        self.value = 0.0


@dataclass(frozen=True)
class _SignalState:
    enter_long: bool = False
    close_long: bool = False
    ready: bool = False


class _SignalEngine:
    def __init__(
        self,
        *,
        iir_fast_length: int,
        iir_slow_length: int,
        alma_period: int,
        alma_alpha: float,
        alma_sigma: float,
    ) -> None:
        self.iir_fast = _IirFilter(iir_fast_length)
        self.iir_slow = _IirFilter(iir_slow_length)
        self.alma_period = alma_period
        self.alma_alpha = alma_alpha
        self.alma_sigma = alma_sigma
        self._fast_hist: deque[float] = deque(maxlen=alma_period + 1)
        self._prev_fast: float | None = None
        self._prev_alma: float | None = None
        self._prev_slow: float | None = None

    def update(self, close: float) -> _SignalState:
        fast = self.iir_fast.update(close)
        slow = self.iir_slow.update(close)
        self._fast_hist.append(fast)
        if len(self._fast_hist) < self.alma_period:
            return _SignalState(ready=False)
        alma_val = _alma(
            list(self._fast_hist),
            self.alma_period,
            self.alma_alpha,
            self.alma_sigma,
        )
        prev_fast = self._prev_fast
        prev_alma = self._prev_alma
        prev_slow = self._prev_slow
        self._prev_fast = fast
        self._prev_alma = alma_val
        self._prev_slow = slow
        if prev_fast is None or prev_alma is None or prev_slow is None:
            return _SignalState(ready=False)
        slow_up = slow > prev_slow
        enter = _crossed_over(prev_fast, prev_alma, fast, alma_val) and slow_up
        close = _crossed_under(prev_fast, prev_alma, fast, alma_val)
        return _SignalState(enter_long=enter, close_long=close, ready=True)

    def reset(self) -> None:
        self.iir_fast.reset()
        self.iir_slow.reset()
        self._fast_hist.clear()
        self._prev_fast = None
        self._prev_alma = None
        self._prev_slow = None


def long_stop_hit(low: float, average_entry: float | None, stop_loss_pct: float) -> bool:
    """Long percent stop from the actual average fill, scaled by 100; unknown entry fails closed."""
    if average_entry is None or average_entry <= 0.0:
        return True
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


STRATEGY_SLUG = "iir-alma-slope-long-only"


class IirAlmaSlopeLongOnlyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    iir_x_length: PositiveInt = 13
    iir_x_resolution_minutes: PositiveInt = 21
    iir_x2_length: PositiveInt = 144
    iir_x2_resolution_minutes: PositiveInt = 233
    chart_minutes: PositiveInt = 5
    alma_period: PositiveInt = 21
    alma_alpha: PositiveFloat = 0.99
    alma_sigma: PositiveFloat = 8.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class IirAlmaSlopeLongOnly(Strategy):
    """IIR fast line crossing its ALMA while the slow IIR slope is up.

    FMZ index 5165 — Combining-Simple-Moving-Average-and-Adaptive-Moving-Average-Strategy.md.
    Executable Pine opens long-only on ``crossover(iirmaOTF, alma(iirmaOTF))`` when the
    slower scaled IIR is rising; ``crossunder`` closes. RSI arrows are plot-only. Source
    ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL`` with Pine ``multiplier`` lengths for a 5m chart.

    Managed runtime (Strategy Refactor V3): each long opening is sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot. A
    ``stop_loss_pct`` stop from the actual average fill, checked on completed bar
    lows, latches a reduce-only exit (cancel orders, keep closing) until flat.
    """

    def __init__(self, config: IirAlmaSlopeLongOnlyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        if config.alma_alpha > 0.99:
            raise ValueError("alma_alpha must be <= 0.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        fast_len = _scale_length(
            int(config.iir_x_resolution_minutes),
            int(config.iir_x_length),
            int(config.chart_minutes),
        )
        slow_len = _scale_length(
            int(config.iir_x2_resolution_minutes),
            int(config.iir_x2_length),
            int(config.chart_minutes),
        )
        self._engine = _SignalEngine(
            iir_fast_length=max(fast_len, 3),
            iir_slow_length=max(slow_len, 3),
            alma_period=int(config.alma_period),
            alma_alpha=float(config.alma_alpha),
            alma_sigma=float(config.alma_sigma),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar.close.as_double(), trade=True)
        self._process(bar, state)

    def _process(self, bar: Bar, state: _SignalState | None) -> None:
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._risk_exit_required(bar):
            self._latch_exit()
            return
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if state.close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if state.enter_long and not is_long and self._current_side() == 0:
            self._enter(close)

    def _advance(self, close: float, *, trade: bool) -> _SignalState | None:
        state = self._engine.update(close)
        if not trade or not state.ready:
            return None
        return state

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                    reduce_only=False,
                ),
            )

    def _risk_exit_required(self, bar: Bar) -> bool:
        """Latch pending, or the long stop from the actual average fill is breached."""
        if self._exit_pending:
            return True
        if self._current_side() == 0:
            return False
        return long_stop_hit(bar.low.as_double(), self._average_entry(), float(self.config.stop_loss_pct))

    def _latch_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if self._current_side() != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._engine.reset()
        self._exit_pending = False
