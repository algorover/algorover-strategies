from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineEma:
    """Maintain an EMA initialized from its first defined observation."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Return the updated EMA, or the prior value for an undefined input."""
        if value is None:
            return self.value
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class RollingWindow:
    """Provide full-window population statistics in Pine-compatible form."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> None:
        self.values.append(value)

    def mean(self) -> float | None:
        """Return the simple mean only after the configured window is full."""
        if len(self.values) != self.values.maxlen:
            return None
        return sum(self.values) / len(self.values)

    def population_stdev(self) -> float | None:
        """Return ``sqrt(mean((x - mean)^2))`` for a full window."""
        mean = self.mean()
        if mean is None:
            return None
        return sqrt(sum((value - mean) ** 2 for value in self.values) / len(self.values))


class MasanakamuraAdx:
    """Reproduce the source's recursive DMI and SMA-smoothed DX calculation."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.smoothed_true_range = 0.0
        self.smoothed_plus = 0.0
        self.smoothed_minus = 0.0
        self.previous_high = 0.0
        self.previous_low = 0.0
        self.previous_close = 0.0
        self.dx = RollingWindow(period)

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        """Return ``(plus_di, minus_di, adx)`` after the DX window initializes."""
        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        high_change = high - self.previous_high
        low_change = self.previous_low - low
        plus = max(high_change, 0.0) if high_change > low_change else 0.0
        minus = max(low_change, 0.0) if low_change > high_change else 0.0
        self.smoothed_true_range += true_range - self.smoothed_true_range / self.period
        self.smoothed_plus += plus - self.smoothed_plus / self.period
        self.smoothed_minus += minus - self.smoothed_minus / self.period
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if self.smoothed_true_range == 0.0:
            return None
        plus_di = 100.0 * self.smoothed_plus / self.smoothed_true_range
        minus_di = 100.0 * self.smoothed_minus / self.smoothed_true_range
        total = plus_di + minus_di
        current_dx = 0.0 if total == 0.0 else 100.0 * abs(plus_di - minus_di) / total
        self.dx.update(current_dx)
        adx = self.dx.mean()
        if adx is None:
            return None
        return plus_di, minus_di, adx


class ParabolicSar:
    """Maintain the source Parabolic SAR state on completed bars."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.value: float | None = None
        self.extreme: float | None = None
        self.acceleration = start
        self.uptrend: bool | None = None
        self.bars = 0

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the next SAR value using the source start, step, and cap."""
        self.bars += 1
        if self.previous_close is None:
            self.previous_high = high
            self.previous_low = low
            self.previous_close = close
            return None
        if self.value is None:
            self.uptrend = close > self.previous_close
            self.extreme = high if self.uptrend else low
            self.value = self.previous_low if self.uptrend else self.previous_high
        else:
            candidate = self.value + self.acceleration * (self.extreme - self.value)  # type: ignore[operator]
            if self.uptrend:
                candidate = min(candidate, self.previous_low)  # type: ignore[arg-type]
                if low < candidate:
                    self.uptrend = False
                    candidate = self.extreme  # type: ignore[assignment]
                    self.extreme = low
                    self.acceleration = self.start
                elif high > self.extreme:  # type: ignore[operator]
                    self.extreme = high
                    self.acceleration = min(self.acceleration + self.increment, self.maximum)
            else:
                candidate = max(candidate, self.previous_high)  # type: ignore[arg-type]
                if high > candidate:
                    self.uptrend = True
                    candidate = self.extreme  # type: ignore[assignment]
                    self.extreme = high
                    self.acceleration = self.start
                elif low < self.extreme:  # type: ignore[operator]
                    self.extreme = low
                    self.acceleration = min(self.acceleration + self.increment, self.maximum)
            self.value = candidate
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        return self.value


@dataclass(frozen=True)
class SignalSnapshot:
    """Completed-bar signal result returned as ``(long, short)`` flags."""

    long: bool
    short: bool


class BadGuySignalEngine:
    """Evaluate the source ADX, range, SAR, volume, momentum, and band rules."""

    def __init__(self) -> None:
        self.adx = MasanakamuraAdx(22)
        self.fast_ema = PineEma(12)
        self.slow_ema = PineEma(16)
        self.momentum_signal = RollingWindow(9)
        self.range_delta_ema = PineEma(19)
        self.range_width_ema = PineEma(37)
        self.previous_source: float | None = None
        self.range_filter: float | None = None
        self.range_up = 0
        self.range_down = 0
        self.sar = ParabolicSar(0.5, 0.2, 0.4)
        self.volume_20 = RollingWindow(20)
        self.volume_33 = RollingWindow(33)
        self.high_20 = RollingWindow(20)

    def update(self, open_: float, high: float, low: float, close: float, volume: float) -> SignalSnapshot:
        """Consume one completed bar and return the source long and short flags."""
        dmi = self.adx.update(high, low, close)
        fast = self.fast_ema.update(open_)
        slow = self.slow_ema.update(open_)
        momentum = None if fast is None or slow is None else fast - slow
        if momentum is not None:
            self.momentum_signal.update(momentum)
        momentum_mean = self.momentum_signal.mean()

        delta = None if self.previous_source is None else abs(open_ - self.previous_source)
        first_width = self.range_delta_ema.update(delta)
        second_width = self.range_width_ema.update(first_width)
        width = None if second_width is None else second_width * 2.5
        previous_filter = self.range_filter
        if width is not None:
            if previous_filter is None:
                self.range_filter = open_ - width
            elif open_ > previous_filter:
                self.range_filter = max(previous_filter, open_ - width)
            else:
                self.range_filter = min(previous_filter, open_ + width)
            if self.range_filter > previous_filter if previous_filter is not None else False:
                self.range_up += 1
                self.range_down = 0
            elif self.range_filter < previous_filter if previous_filter is not None else False:
                self.range_down += 1
                self.range_up = 0
        self.previous_source = open_

        sar = self.sar.update(high, low, close)
        self.volume_20.update(volume)
        self.volume_33.update(volume)
        self.high_20.update(high)
        volume_20_mean = self.volume_20.mean()
        volume_33_mean = self.volume_33.mean()
        high_mean = self.high_20.mean()
        high_stdev = self.high_20.population_stdev()

        ready = (
            dmi is not None
            and momentum is not None
            and momentum_mean is not None
            and width is not None
            and self.range_filter is not None
            and sar is not None
            and volume_20_mean is not None
            and volume_33_mean is not None
            and high_mean is not None
            and high_stdev is not None
        )
        if not ready:
            return SignalSnapshot(False, False)

        plus_di, minus_di, adx = dmi
        long_adx = plus_di > minus_di and adx > 19.0
        short_adx = plus_di < minus_di and adx > 19.0
        long_momentum = momentum > momentum_mean  # type: ignore[operator]
        short_momentum = momentum < momentum_mean  # type: ignore[operator]
        long_range = high > self.range_filter + width and self.range_up > 0
        short_range = low < self.range_filter - width and self.range_down > 0
        long_sar = sar < close
        short_sar = sar > close
        high_volume = volume > volume_20_mean * 3.3  # type: ignore[operator]
        base_volume = volume > volume_33_mean * 2.7  # type: ignore[operator]
        upper_band = high_mean + high_stdev * 3.0  # type: ignore[operator]
        lower_band = high_mean - high_stdev * 3.0  # type: ignore[operator]
        long_primary = long_adx and base_volume and long_range and long_sar and long_momentum
        short_primary = short_adx and base_volume and short_range and short_sar and short_momentum
        long_band = long_adx and close > upper_band and high_volume and base_volume and long_range and long_momentum
        short_band = short_adx and close > lower_band and high_volume and base_volume and short_range and short_momentum
        return SignalSnapshot(long_primary or long_band, short_primary or short_band)


class BadGuyStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving FMZ 380294 signals with managed entry sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_long_pct: PositiveFloat = 0.7
    take_profit_short_pct: PositiveFloat = 0.9
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60


class BadGuyStrategy(Strategy):
    """Four-hour bar migration of the FMZ bidirectional signal strategy."""

    def __init__(self, config: BadGuyStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 4 * 60 * 60:
            raise ValueError("bar_type must use the source four-hour timeframe")
        self.instrument: Instrument | None = None
        self.signals = BadGuySignalEngine()
        self.signal_regime: OrderSide | None = None
        self.entry_reference: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def _update_signals(self, bar: Bar) -> SignalSnapshot:
        """Convert a Nautilus bar into the source engine's primitive values."""
        return self.signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar) or data.bar_type != self.config.bar_type:
            return
        snapshot = self._update_signals(data)
        self._advance_regime(snapshot)

    def _advance_regime(self, snapshot: SignalSnapshot) -> OrderSide | None:
        """Return an entry side only when the source condition changes direction."""
        desired = OrderSide.BUY if snapshot.long else OrderSide.SELL if snapshot.short else None
        if desired is None:
            return None
        previous = self.signal_regime
        self.signal_regime = desired
        return desired if previous is not None and previous != desired else None

    def _exit_state(self, bar: Bar) -> tuple[bool, bool]:
        """Return ``(exit_hit, same_bar_reentry_allowed)`` for the active side."""
        if self.entry_reference is None:
            return False, False
        if self.portfolio.is_net_long(self.config.instrument_id):
            take_profit = self.entry_reference * (1.0 + self.config.take_profit_long_pct / 100.0)
            stop_loss = self.entry_reference * (1.0 - self.config.stop_loss_pct / 100.0)
            profit_hit = bar.high.as_double() >= take_profit
            stop_hit = bar.low.as_double() <= stop_loss
            manual_trigger = bar.high.as_double() > take_profit or (stop_hit and bar.open.as_double() >= stop_loss)
            return profit_hit or stop_hit, manual_trigger
        if self.portfolio.is_net_short(self.config.instrument_id):
            take_profit = self.entry_reference * (1.0 - self.config.take_profit_short_pct / 100.0)
            stop_loss = self.entry_reference * (1.0 + self.config.stop_loss_pct / 100.0)
            profit_hit = bar.low.as_double() <= take_profit
            stop_hit = bar.high.as_double() >= stop_loss
            manual_trigger = bar.low.as_double() < take_profit or (stop_hit and bar.open.as_double() <= stop_loss)
            return profit_hit or stop_hit, manual_trigger
        return False, False

    def _submit_entry(self, side: OrderSide, reference_price: float) -> None:
        """Submit one bounded managed entry and retain its signal-bar reference price."""
        if self.instrument is None:
            return
        quantity = self._entry_quantity(reference_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)
        self.entry_reference = reference_price

    def _entry_quantity(self, price: float):
        """Calculate a rounded entry while counting live gross and reserved exposure."""
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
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
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bad-guy-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bad-guy-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        snapshot = self._update_signals(bar)
        entry_side = self._advance_regime(snapshot)
        exited, reentry_allowed = self._exit_state(bar)
        if exited:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if reentry_allowed and snapshot.long:
                entry_side = OrderSide.BUY
            elif reentry_allowed and snapshot.short:
                entry_side = OrderSide.SELL
        if entry_side is None:
            return
        has_opposite = (
            entry_side == OrderSide.BUY and self.portfolio.is_net_short(self.config.instrument_id)
        ) or (
            entry_side == OrderSide.SELL and self.portfolio.is_net_long(self.config.instrument_id)
        )
        if has_opposite:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_entry(entry_side, bar.close.as_double())

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = BadGuySignalEngine()
        self.signal_regime = None
        self.entry_reference = None
