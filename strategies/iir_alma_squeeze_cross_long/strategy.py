from __future__ import annotations

import math
from collections import deque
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


def _scaled_length(resolution_minutes: int, base_length: int, chart_minutes: int = 1) -> int:
    return max(int(round(base_length * resolution_minutes / chart_minutes)), 1)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period


class _IirMa:
    """Infinite impulse response moving average from Pine iirma()."""

    def __init__(self, length: int) -> None:
        self.length = max(int(length), 1)
        self._src: deque[float] = deque(maxlen=4)
        self._out: deque[float] = deque(maxlen=4)

    def update(self, src: float) -> float:
        self._src.append(src)
        if len(self._src) < 4 or len(self._out) < 3:
            self._out.append(src)
            return src
        cf = 2.0 * math.tan(2.0 * math.pi * (1.0 / self.length) / 2.0)
        cf2 = cf * cf
        cf3 = cf2 * cf
        a0 = 8.0 + 8.0 * cf + 4.0 * cf2 + cf3
        a1 = -24.0 - 8.0 * cf + 4.0 * cf2 + 3.0 * cf3
        a2 = 24.0 - 8.0 * cf - 4.0 * cf2 + 3.0 * cf3
        a3 = -8.0 + 8.0 * cf - 4.0 * cf2 + cf3
        c = cf3 / a0
        d0 = -a1 / a0
        d1 = -a2 / a0
        d2 = -a3 / a0
        s = list(self._src)
        o = list(self._out)
        out = (
            c * (s[-1] + s[0])
            + 3.0 * c * (s[-2] + s[-3])
            + d0 * o[-1]
            + d1 * o[-2]
            + d2 * o[-3]
        )
        self._out.append(out)
        return out


class _Alma:
    def __init__(self, period: int, offset: float, sigma: float) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        m = offset * (period - 1)
        s = period / sigma
        self._weights = [math.exp(-((i - m) ** 2) / (2.0 * s * s)) for i in range(period)]
        self._w_sum = sum(self._weights)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        window = list(self._values)
        total = sum(window[self.period - 1 - i] * w for i, w in enumerate(self._weights))
        return total / self._w_sum


def long_stop_hit(low: float, average_entry: float | None, stop_loss_pct: float) -> bool:
    """Long percent stop from the actual average fill, scaled by 100; unknown entry fails closed."""
    if average_entry is None or average_entry <= 0.0:
        return True
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


STRATEGY_SLUG = "iir-alma-squeeze-cross-long"


class IirAlmaSqueezeCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    iir_x_length: PositiveInt = 555
    iir_x_resolution: PositiveInt = 30
    iir_x2_length: PositiveInt = 13
    iir_x2_resolution: PositiveInt = 5
    alma_period: PositiveInt = 15
    alma_alpha: PositiveFloat = 0.7
    alma_sigma: PositiveFloat = 500.0
    ma_resolution: PositiveInt = 960
    ma_length_1: PositiveInt = 8
    ma_length_2: PositiveInt = 13
    ma_length_3: PositiveInt = 34
    loose_squeeze_pct: PositiveFloat = 1.1
    iir_resolution: PositiveInt = 60
    iir_squeeze_pct: PositiveFloat = 0.8
    iir_length_1: PositiveInt = 34
    iir_length_2: PositiveInt = 144
    iir_length_3: PositiveInt = 720
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42


class IirAlmaSqueezeCrossLong(Strategy):
    """IIR crossed above ALMA-of-IIR long with dual squeeze filters.

    FMZ index 4544 (并联移动平均线与无限脉冲响应均线策略Combined-Moving-Average-and-Infinite-Impulse-Response-Line-Strategy.md).
    Executable Pine long-only: ``crossover(iirmaOTF, alma(iirmaOTF))`` when fast IIR slope filter
    passes and neither SMA nor IIR squeeze flags are set; exit on ``crossunder``. Source
    ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``; ``multiplier()`` lengths kept at chart 1m scale.

    Managed runtime (Strategy Refactor V3): each long opening is sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot. A
    ``stop_loss_pct`` stop from the actual average fill, checked on completed bar
    lows, latches a reduce-only exit (cancel orders, keep closing) until flat.
    """

    def __init__(self, config: IirAlmaSqueezeCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        chart_min = 1
        iir_fast_len = _scaled_length(int(config.iir_x_resolution), int(config.iir_x_length), chart_min)
        iir_slope_len = _scaled_length(int(config.iir_x2_resolution), int(config.iir_x2_length), chart_min)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._iir_fast = _IirMa(iir_fast_len)
        self._iir_slope = _IirMa(iir_slope_len)
        self._iir_slope_hist: deque[float] = deque(maxlen=11)
        self._alma = _Alma(int(config.alma_period), float(config.alma_alpha), float(config.alma_sigma))
        self._ma1 = _RollingSma(_scaled_length(int(config.ma_resolution), int(config.ma_length_1), chart_min))
        self._ma2 = _RollingSma(_scaled_length(int(config.ma_resolution), int(config.ma_length_2), chart_min))
        self._ma3 = _RollingSma(_scaled_length(int(config.ma_resolution), int(config.ma_length_3), chart_min))
        self._iir1 = _IirMa(_scaled_length(int(config.iir_resolution), int(config.iir_length_1), chart_min))
        self._iir2 = _IirMa(_scaled_length(int(config.iir_resolution), int(config.iir_length_2), chart_min))
        self._iir3 = _IirMa(_scaled_length(int(config.iir_resolution), int(config.iir_length_3), chart_min))
        self._prev_iir_fast: float | None = None
        self._prev_alma: float | None = None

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._risk_exit_required(bar):
            if not self._has_pending():
                # Keep the source indicator stream: it advances on every bar without pending orders.
                self._advance(bar.close.as_double(), trade=True)
            self._latch_exit()
            return
        if self._has_pending():
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        if signals is None:
            return
        entry, exit_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and exit_sig:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if entry and not is_long and self._current_side() == 0:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _squeeze_flags(self, close: float) -> tuple[bool, bool]:
        ma1 = self._ma1.update(close)
        ma2 = self._ma2.update(close)
        ma3 = self._ma3.update(close)
        infast = False
        if ma1 is not None and ma2 is not None and ma3 is not None:
            madist1 = abs(ma1 - ma2)
            madist2 = abs(ma1 - ma3)
            single_pct = close / 100.0
            infast = max(madist1, madist2) <= single_pct * float(self.config.loose_squeeze_pct)
        iir1 = self._iir1.update(close)
        iir2 = self._iir2.update(close)
        iir3 = self._iir3.update(close)
        intight = False
        if iir1 is not None and iir2 is not None and iir3 is not None:
            dist = abs(iir1 - iir2)
            single_pct = close / 100.0
            thresh = float(self.config.iir_squeeze_pct) * single_pct
            if dist < thresh and close >= iir1:
                intight = close >= iir2 and close >= iir3
        return infast, intight

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool] | None:
        infast, intight = self._squeeze_flags(close)
        iir_fast = self._iir_fast.update(close)
        iir_slope = self._iir_slope.update(close)
        self._iir_slope_hist.append(iir_slope)
        alma = self._alma.update(iir_fast)
        if alma is None:
            self._prev_iir_fast = iir_fast
            self._prev_alma = alma
            return None
        iirma2_up = True
        if len(self._iir_slope_hist) >= 11:
            prev = self._iir_slope_hist[0]
            if prev != 0.0:
                iirma2_up = (self._iir_slope_hist[-1] / prev) * 100.0 > 0.0
        entry = exit_sig = False
        prev_fast = self._prev_iir_fast
        prev_alma = self._prev_alma
        if trade and prev_fast is not None and prev_alma is not None:
            if (
                _crossed_over(prev_fast, prev_alma, iir_fast, alma)
                and iirma2_up
                and not infast
                and not intight
            ):
                entry = True
            if _crossed_under(prev_fast, prev_alma, iir_fast, alma):
                exit_sig = True
        self._prev_iir_fast = iir_fast
        self._prev_alma = alma
        if not trade:
            return None
        return entry, exit_sig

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
        self._exit_pending = False
