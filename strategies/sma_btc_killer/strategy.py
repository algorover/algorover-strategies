from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


STRATEGY_SLUG = "sma-btc-killer"


class WilderRma:
    """Calculate Pine's RMA with a simple-average seed."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class MasanakamuraAdx:
    """Reproduce the source's recursive MASANAKAMURA ADX variant."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._dx_values: deque[float] = deque(maxlen=period)
        self.plus: float | None = None
        self.minus: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        previous_high = self._previous_high or 0.0
        previous_low = self._previous_low or 0.0
        previous_close = self._previous_close or 0.0
        true_range = max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close),
        )
        high_change = high - previous_high
        low_change = previous_low - low
        plus_dm = max(high_change, 0.0) if high_change > low_change else 0.0
        minus_dm = max(low_change, 0.0) if low_change > high_change else 0.0

        self._smoothed_tr += true_range - self._smoothed_tr / self.period
        self._smoothed_plus += plus_dm - self._smoothed_plus / self.period
        self._smoothed_minus += minus_dm - self._smoothed_minus / self.period
        if self._smoothed_tr > 0.0:
            self.plus = 100.0 * self._smoothed_plus / self._smoothed_tr
            self.minus = 100.0 * self._smoothed_minus / self._smoothed_tr
            total = self.plus + self.minus
            if total > 0.0:
                self._dx_values.append(100.0 * abs(self.plus - self.minus) / total)
                if len(self._dx_values) == self.period:
                    self.value = sum(self._dx_values) / self.period

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._dx_values.clear()
        self.plus = None
        self.minus = None
        self.value = None


class HilbertKamaCloud:
    """Calculate the source KAMA cloud direction, including its Hilbert alpha."""

    def __init__(self, efficiency_period: int) -> None:
        if efficiency_period <= 0:
            raise ValueError("efficiency_period must be positive")
        self.efficiency_period = efficiency_period
        history_size = max(efficiency_period + 1, 16)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._changes: deque[float] = deque(maxlen=efficiency_period)
        self._smooth: deque[float] = deque(maxlen=7)
        self._detrender: deque[float] = deque(maxlen=7)
        self._i1: deque[float] = deque(maxlen=7)
        self._q1: deque[float] = deque(maxlen=7)
        self._i2 = 0.0
        self._q2 = 0.0
        self._re = 0.0
        self._im = 0.0
        self._mesa_period = 0.0
        self._phase = 0.0
        self._mama = 0.0
        self._fama = 0.0
        self.value: float | None = None
        self.previous_value: float | None = None

    @staticmethod
    def _lag(values: deque[float], lag: int) -> float:
        return values[-1 - lag] if len(values) > lag else 0.0

    @classmethod
    def _hilbert(cls, values: deque[float]) -> float:
        return (
            0.0962 * cls._lag(values, 0)
            + 0.5769 * cls._lag(values, 2)
            - 0.5769 * cls._lag(values, 4)
            - 0.0962 * cls._lag(values, 6)
        )

    def update(self, close: float) -> None:
        previous_close = self._closes[-1] if self._closes else None
        self._closes.append(close)
        if previous_close is not None:
            self._changes.append(abs(close - previous_close))

        smooth = (
            4.0 * close
            + 3.0 * self._lag(self._closes, 1)
            + 2.0 * self._lag(self._closes, 2)
            + self._lag(self._closes, 3)
        ) / 10.0
        self._smooth.append(smooth)
        period_multiplier = 0.075 * self._mesa_period + 0.54
        detrender = self._hilbert(self._smooth) * period_multiplier
        self._detrender.append(detrender)
        i1 = self._lag(self._detrender, 3)
        self._i1.append(i1)
        q1 = self._hilbert(self._detrender) * period_multiplier
        self._q1.append(q1)
        ji = self._hilbert(self._i1) * period_multiplier
        jq = self._hilbert(self._q1) * period_multiplier

        previous_i2 = self._i2
        previous_q2 = self._q2
        self._i2 = 0.2 * (i1 - jq) + 0.8 * previous_i2
        self._q2 = 0.2 * (q1 + ji) + 0.8 * previous_q2
        raw_re = self._i2 * previous_i2 + self._q2 * previous_q2
        raw_im = self._i2 * previous_q2 - self._q2 * previous_i2
        self._re = 0.2 * raw_re + 0.8 * self._re
        self._im = 0.2 * raw_im + 0.8 * self._im

        previous_period = self._mesa_period
        period = previous_period
        if self._re != 0.0 and self._im != 0.0:
            period = 2.0 * math.pi / math.atan(self._im / self._re)
        if period > 1.5 * previous_period:
            period = 1.5 * previous_period
        if period < 0.67 * previous_period:
            period = 0.67 * previous_period
        period = min(max(period, 6.0), 50.0)
        self._mesa_period = 0.2 * period + 0.8 * previous_period

        phase = 180.0 / math.pi * math.atan(q1 / i1) if i1 != 0.0 else 0.0
        delta_phase = max(self._phase - phase, 1.0)
        self._phase = phase
        if len(self._closes) <= self.efficiency_period:
            return
        denominator = sum(self._changes)
        if denominator == 0.0:
            return
        efficiency = abs(close - self._lag(self._closes, self.efficiency_period)) / denominator
        alpha_a = max(efficiency / delta_phase, efficiency * 0.1)
        alpha_b = alpha_a / 2.0
        self._mama = alpha_a * close + (1.0 - alpha_a) * self._mama
        self._fama = alpha_b * self._mama + (1.0 - alpha_b) * self._fama
        kama_alpha = ((efficiency * (alpha_b - alpha_a)) + alpha_a) ** 2
        self.previous_value = self.value
        prior_kama = self.value or 0.0
        self.value = kama_alpha * close + (1.0 - kama_alpha) * prior_kama

    @property
    def rising(self) -> bool:
        return (
            self.value is not None
            and self.previous_value is not None
            and self.value > self.previous_value
        )

    @property
    def falling(self) -> bool:
        return (
            self.value is not None
            and self.previous_value is not None
            and self.value < self.previous_value
        )

    def reset(self) -> None:
        self.__init__(self.efficiency_period)


class PivotAtrTrail:
    """Reproduce the confirmed-pivot ATR trail and return trend-flip signals."""

    def __init__(self, pivot_period: int, factor: float, atr_period: int) -> None:
        if pivot_period <= 0 or atr_period <= 0:
            raise ValueError("periods must be positive")
        self.pivot_period = pivot_period
        self.factor = factor
        self._atr = WilderRma(atr_period)
        self._highs: deque[float] = deque(maxlen=2 * pivot_period + 1)
        self._lows: deque[float] = deque(maxlen=2 * pivot_period + 1)
        self._previous_close: float | None = None
        self._center: float | None = None
        self._upper_trail: float | None = None
        self._lower_trail: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        atr = self._atr.update(true_range)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            pivot_high = self._highs[self.pivot_period]
            pivot_low = self._lows[self.pivot_period]
            confirmed_high = pivot_high if pivot_high == max(self._highs) else None
            confirmed_low = pivot_low if pivot_low == min(self._lows) else None
            last_pivot = confirmed_high if confirmed_high is not None else confirmed_low
            if last_pivot is not None:
                self._center = (
                    last_pivot
                    if self._center is None
                    else (2.0 * self._center + last_pivot) / 3.0
                )

        previous_trend = self.trend
        previous_upper = self._upper_trail
        previous_lower = self._lower_trail
        if self._center is not None and atr is not None:
            raw_upper = self._center - self.factor * atr
            raw_lower = self._center + self.factor * atr
            if (
                self._previous_close is not None
                and previous_upper is not None
                and self._previous_close > previous_upper
            ):
                self._upper_trail = max(raw_upper, previous_upper)
            else:
                self._upper_trail = raw_upper
            if (
                self._previous_close is not None
                and previous_lower is not None
                and self._previous_close < previous_lower
            ):
                self._lower_trail = min(raw_lower, previous_lower)
            else:
                self._lower_trail = raw_lower
            if previous_lower is not None and close > previous_lower:
                self.trend = 1
            elif previous_upper is not None and close < previous_upper:
                self.trend = -1

        self._previous_close = close
        bearish_flip = self.trend == -1 and previous_trend == 1
        bullish_flip = self.trend == 1 and previous_trend == -1
        return bearish_flip, bullish_flip

    def reset(self) -> None:
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._center = None
        self._upper_trail = None
        self._lower_trail = None
        self.trend = 1


def source_entry_signals(
    *,
    close: float,
    sma_values: tuple[float | None, float | None, float | None],
    di_plus: float | None,
    di_minus: float | None,
    adx: float | None,
    adx_threshold: float,
    cloud_rising: bool,
    cloud_falling: bool,
) -> tuple[bool, bool]:
    """Return the source long and short signals, in that order."""
    if any(value is None for value in sma_values):
        return False, False
    if di_plus is None or di_minus is None or adx is None:
        return False, False
    sma1, sma2, sma3 = sma_values
    long_signal = (
        di_plus > di_minus
        and adx > adx_threshold
        and cloud_rising
        and sma1 < close
        and sma2 < close
        and sma3 < close
    )
    short_signal = (
        di_plus < di_minus
        and adx > adx_threshold
        and cloud_falling
        and sma1 > close
        and sma2 > close
        and sma3 > close
    )
    return long_signal, short_signal


class AlternatingConditionState:
    """Track the source's one-bar-delayed alternating condition timestamps."""

    def __init__(self) -> None:
        self._previous_long = False
        self._previous_short = False
        self._condition = 0
        self._last_long = -1
        self._last_short = -1
        self._index = 0

    def update(self, long_signal: bool, short_signal: bool) -> tuple[bool, bool]:
        long_condition = self._previous_long and self._condition == -1
        short_condition = self._previous_short and self._condition == 1
        if long_condition:
            self._last_long = self._index
        if short_condition:
            self._last_short = self._index
        if self._previous_long:
            self._condition = 1
        elif self._previous_short:
            self._condition = -1
        self._previous_long = long_signal
        self._previous_short = short_signal
        self._index += 1
        return self._last_long > self._last_short, self._last_short > self._last_long

    def reset(self) -> None:
        self.__init__()


@dataclass(frozen=True)
class SourceSnapshot:
    """Source signal result: entries first, followed by a close-all flag."""

    long_entry: bool
    short_entry: bool
    close_all: bool


class SourceModel:
    """Combine the source indicators and delayed close-state bookkeeping."""

    def __init__(
        self,
        *,
        sma_lengths: tuple[int, int, int],
        adx_length: int,
        adx_threshold: float,
        cloud_length: int,
        pivot_period: int,
        atr_factor: float,
        atr_period: int,
    ) -> None:
        self.sma_lengths = sma_lengths
        self.adx_threshold = adx_threshold
        self._closes: deque[float] = deque(maxlen=max(sma_lengths))
        self.adx = MasanakamuraAdx(adx_length)
        self.cloud = HilbertKamaCloud(cloud_length)
        self.trail = PivotAtrTrail(pivot_period, atr_factor, atr_period)
        self.conditions = AlternatingConditionState()

    def update(self, high: float, low: float, close: float) -> SourceSnapshot:
        self._closes.append(close)
        sma_values = tuple(
            sum(list(self._closes)[-length:]) / length if len(self._closes) >= length else None
            for length in self.sma_lengths
        )
        self.adx.update(high, low, close)
        self.cloud.update(close)
        bearish_flip, bullish_flip = self.trail.update(high, low, close)
        long_entry, short_entry = source_entry_signals(
            close=close,
            sma_values=sma_values,
            di_plus=self.adx.plus,
            di_minus=self.adx.minus,
            adx=self.adx.value,
            adx_threshold=self.adx_threshold,
            cloud_rising=self.cloud.rising,
            cloud_falling=self.cloud.falling,
        )
        in_long, in_short = self.conditions.update(long_entry, short_entry)
        return SourceSnapshot(
            long_entry=long_entry,
            short_entry=short_entry,
            close_all=(bearish_flip and in_long) or (bullish_flip and in_short),
        )

    def reset(self) -> None:
        self._closes.clear()
        self.adx.reset()
        self.cloud.reset()
        self.trail.reset()
        self.conditions.reset()


class SmaBtcKillerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 363766."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_length_1: PositiveInt = 14
    sma_length_2: PositiveInt = 28
    sma_length_3: PositiveInt = 55
    adx_length: PositiveInt = 29
    adx_threshold: float = 21.0
    cloud_length: PositiveInt = 11
    pivot_period: PositiveInt = 18
    atr_factor: PositiveFloat = 5.0
    atr_period: PositiveInt = 6
    warmup_days: PositiveInt = 10
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.2e-05


class SmaBtcKillerStrategy(Strategy):
    """Bar strategy preserving the source entries, reversals, and ATR exits.

    Strategy Refactor V3 (2026-09-26): the source fixed 1 HYPE order is mapped to
    ``leverage x order_fraction`` of initial capital (leverage 10, median daily
    HYPEUSDT close 61.133 over the benchmark window 2026-05-22..2026-08-20) and every
    opening order goes through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source one-order reversal (open quantity plus the
    configured quantity) is replaced by a reduce-only close first; the new side opens only
    in ``on_position_closed`` once flat with nothing pending. The pivot ATR trend-flip
    close stays a signal exit and suppresses entries on its bar; the added
    ``stop_loss_pct`` (not in the source) is the loss exit: a completed bar beyond it from
    the actual average entry cancels orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: SmaBtcKillerConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.model = SourceModel(
            sma_lengths=(config.sma_length_1, config.sma_length_2, config.sma_length_3),
            adx_length=config.adx_length,
            adx_threshold=config.adx_threshold,
            cloud_length=config.cloud_length,
            pivot_period=config.pivot_period,
            atr_factor=config.atr_factor,
            atr_period=config.atr_period,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        snapshot = self.model.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        current_side = self._current_side()
        in_position = current_side != 0
        stop_hit = in_position and self._stop_hit(bar, is_long=current_side == 1)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            current_side = 0
            in_position = False
        if snapshot.close_all:
            # Source closes everything after its entries on this bar, so no entry is opened.
            if in_position:
                self.close_all_positions(iid, reduce_only=True)
            return
        target = 1 if snapshot.long_entry else -1 if snapshot.short_entry else 0
        if target == 0 or target == current_side:
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            if not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, close)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
        self._exit_pending = False
        self._deferred_entry = None
