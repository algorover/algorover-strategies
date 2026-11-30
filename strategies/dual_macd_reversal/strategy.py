from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-macd-reversal"


def crossed_under(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""
    return previous_left >= previous_right and left < right


def crossed_over(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def primary_entry_signal(macd: float, signal: float, delta: float, previous_delta: float, higher_delta: float) -> bool:
    """Reproduce the source primary long-entry expression."""
    threshold = 1.05 * signal if signal > 0.0 else -(1.0 / 1.05) * abs(macd)
    return macd > threshold and higher_delta > 0.0 and delta > previous_delta


def stop_reentry_signal(
    previous_low: float,
    previous_stop: float,
    low: float,
    stop: float,
    close: float,
) -> bool:
    """Reproduce the source low-over-stop re-entry and stop-slope bounds."""
    stop_change = stop - previous_stop
    bound = close * 0.005
    return crossed_over(previous_low, previous_stop, low, stop) and -bound < stop_change < bound


class _Ema:
    """Small Pine-style EMA with explicit warm-up accounting."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.count = 0
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.count >= self.period

    def update(self, value: float) -> float:
        if self.count == 0:
            self.value = value
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value += alpha * (value - self.value)
        self.count += 1
        return self.value

    def reset(self) -> None:
        self.count = 0
        self.value = 0.0


class _RollingMean:
    """Fixed-width mean and mean absolute deviation used by the source."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def mean(self) -> float:
        return sum(self.values) / len(self.values)

    @property
    def deviation(self) -> float:
        average = self.mean
        return sum(abs(value - average) for value in self.values) / len(self.values)

    def update(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _Macd:
    """EMA MACD line, signal line, and histogram."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int) -> None:
        self.fast = _Ema(fast_length)
        self.slow = _Ema(slow_length)
        self.signal = _Ema(signal_length)
        self.line = 0.0
        self.delta = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update(self, close: float) -> None:
        self.line = self.fast.update(close) - self.slow.update(close)
        self.delta = self.line - self.signal.update(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0
        self.delta = 0.0


class _TurningPointDivergence:
    """Track the source counter resets and compare consecutive turning points."""

    def __init__(self) -> None:
        self.count = 0.0
        self.counter = 0
        self.point_price = 0.0
        self.point_value = 0.0

    def update(
        self,
        *,
        rising: bool,
        previous_close: float,
        previous_value: float,
        price_drop: float,
        value_gain: float,
        negative_now: bool,
        negative_previous: bool,
    ) -> bool:
        previous_count = self.count
        previous_counter = self.counter
        previous_point_price = self.point_price
        previous_point_value = self.point_value
        if rising:
            self.count += 1.0
        self.counter = previous_counter + 1 if self.count - previous_count == 0.0 else 0
        if self.counter - previous_counter < 0:
            self.point_price = previous_close
            self.point_value = previous_value
        return (
            self.point_price - previous_point_price < -price_drop
            and self.point_value - previous_point_value > value_gain
            and negative_now
            and negative_previous
        )

    def reset(self) -> None:
        self.count = 0.0
        self.counter = 0
        self.point_price = 0.0
        self.point_value = 0.0


class _SourceSignals:
    """Maintain the source MACD, RVI, volume-CCI, and divergence state."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int, cci_length: int) -> None:
        self.macd = _Macd(fast_length, slow_length, signal_length)
        self.stop_ema = _Ema(10)
        self.macd_smoother = _Ema(5)
        self.rvi_smoother = _Ema(3)
        self.cci_smoother = _Ema(3)
        self.volume_price_ema = _Ema(cci_length)
        self.volume_ema = _Ema(cci_length)
        self.volume_price_mean = _RollingMean(cci_length)
        self.rvi_numerator = _RollingMean(10)
        self.rvi_denominator = _RollingMean(10)
        self.co: deque[float] = deque(maxlen=4)
        self.hl: deque[float] = deque(maxlen=4)
        self.macd_divergence = _TurningPointDivergence()
        self.rvi_divergence = _TurningPointDivergence()
        self.cci_divergence = _TurningPointDivergence()
        self.previous_close: float | None = None
        self.previous_low: float | None = None
        self.previous_delta: float | None = None
        self.previous_stop: float | None = None
        self.previous_macd = 0.0
        self.previous_dmacd = 0.0
        self.previous_drvi = 0.0
        self.previous_cci = 0.0
        self.previous_cfi = 0.0

    def update(self, open_: float, high: float, low: float, close: float, volume: float, stop_factor: float) -> dict[str, float | bool]:
        """Update one hourly bar and return source values needed for decisions."""
        self.macd.update(close)
        stop = stop_factor * self.stop_ema.update(close)
        smoothed_macd = self.macd_smoother.update(self.macd.line)
        dmacd = smoothed_macd if self.macd.line < 0.0 else 0.0

        self.co.append(close - open_)
        self.hl.append(high - low)
        rvi = 0.0
        if len(self.co) == 4:
            numerator = (self.co[3] + 2.0 * self.co[2] + 2.0 * self.co[1] + self.co[0]) / 6.0
            denominator = (self.hl[3] + 2.0 * self.hl[2] + 2.0 * self.hl[1] + self.hl[0]) / 6.0
            self.rvi_numerator.update(numerator)
            self.rvi_denominator.update(denominator)
            total_denominator = sum(self.rvi_denominator.values)
            if total_denominator != 0.0:
                rvi = sum(self.rvi_numerator.values) / total_denominator
        drvi = 0.0
        if self.rvi_numerator.initialized and self.rvi_denominator.initialized:
            smoothed_rvi = self.rvi_smoother.update(rvi - 0.2)
            drvi = smoothed_rvi if rvi < 0.2 else 0.0

        average_volume_price = self.volume_price_ema.update(volume * close)
        average_volume = self.volume_ema.update(volume)
        volume_price = average_volume_price / average_volume if average_volume != 0.0 else 0.0
        self.volume_price_mean.update(volume_price)
        cci = 0.0
        if self.volume_price_mean.initialized:
            deviation = self.volume_price_mean.deviation
            if deviation != 0.0:
                cci = (volume_price - self.volume_price_mean.mean) / (0.015 * deviation)
        cfi = 0.0
        if self.volume_price_mean.initialized:
            smoothed_cci = self.cci_smoother.update(cci)
            cfi = smoothed_cci if cci < 0.0 else 0.0

        macd_bull = False
        rvi_bull = False
        cci_bull = False
        if self.previous_close is not None:
            macd_bull = self.macd_divergence.update(
                rising=dmacd > self.previous_dmacd,
                previous_close=self.previous_close,
                previous_value=self.previous_macd,
                price_drop=close * 0.005,
                value_gain=0.02 * abs(self.macd.line),
                negative_now=self.macd.line < 0.0,
                negative_previous=self.previous_macd < 0.0,
            )
            rvi_bull = self.rvi_divergence.update(
                rising=drvi > self.previous_drvi,
                previous_close=self.previous_close,
                previous_value=self.previous_drvi,
                price_drop=close * 0.005,
                value_gain=0.02,
                negative_now=drvi < 0.0,
                negative_previous=self.previous_drvi < 0.0,
            )
            cci_bull = self.cci_divergence.update(
                rising=cfi > self.previous_cfi,
                previous_close=self.previous_close,
                previous_value=self.previous_cci,
                price_drop=close * 0.003,
                value_gain=20.0,
                negative_now=cci < -95.0,
                negative_previous=self.previous_cci < -95.0,
            )

        result: dict[str, float | bool] = {
            "delta": self.macd.delta,
            "previous_delta": self.previous_delta if self.previous_delta is not None else self.macd.delta,
            "stop": stop,
            "previous_stop": self.previous_stop if self.previous_stop is not None else stop,
            "previous_low": self.previous_low if self.previous_low is not None else low,
            "previous_close": self.previous_close if self.previous_close is not None else close,
            "divergence_entry": macd_bull or rvi_bull or cci_bull,
            "ready": self.macd.initialized and self.stop_ema.initialized and self.volume_price_mean.initialized,
        }
        self.previous_close = close
        self.previous_low = low
        self.previous_delta = self.macd.delta
        self.previous_stop = stop
        self.previous_macd = self.macd.line
        self.previous_dmacd = dmacd
        self.previous_drvi = drvi
        self.previous_cci = cci
        self.previous_cfi = cfi
        return result

    def reset(self) -> None:
        self.__init__(self.macd.fast.period, self.macd.slow.period, self.macd.signal.period, self.volume_ema.period)


class DualMacdReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-MACD reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    macd_length: PositiveInt = 9
    stop_factor: PositiveFloat = 0.95
    short_period: PositiveInt = 26
    long_period: PositiveInt = 12
    smoothing_period: PositiveInt = 9
    cci_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class DualMacdReversalStrategy(Strategy):
    """Bar-based migration of FMZ strategy 438502.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (managed ``order_fraction`` replaces the source fixed cash
    order value). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage below the actual average
    entry price and latches (cancel open orders, keep closing) until flat with nothing
    pending; the source MACD and stop-line exits are kept.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualMacdReversalConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signals = _SourceSignals(config.fast_length, config.slow_length, config.macd_length, config.cci_length)
        self.higher_macd = _Macd(config.fast_length, config.slow_length, config.macd_length)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None:
            return
        entry, exit_signal = signals
        if is_long:
            if exit_signal and not self._has_pending():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if in_position or self._has_pending():
            return
        if entry:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        """Update source state; return ``(entry, exit_signal)`` for a tradable bar."""
        close = bar.close.as_double()
        low = bar.low.as_double()
        values = self.signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            low,
            close,
            bar.volume.as_double(),
            self.config.stop_factor,
        )
        if (bar.ts_event // 1_000_000_000) % (6 * 60 * 60) == 0:
            self.higher_macd.update(close)
        if not trade or not bool(values["ready"]) or not self.higher_macd.initialized:
            return None

        delta = float(values["delta"])
        previous_delta = float(values["previous_delta"])
        stop = float(values["stop"])
        previous_stop = float(values["previous_stop"])
        exit_signal = crossed_under(previous_delta, 0.0, delta, 0.0) or crossed_under(
            float(values["previous_close"]),
            previous_stop,
            close,
            stop,
        )
        entry = primary_entry_signal(
            self.signals.macd.line,
            self.signals.macd.signal.value,
            delta,
            previous_delta,
            self.higher_macd.delta,
        )
        entry = entry or stop_reentry_signal(
            float(values["previous_low"]),
            previous_stop,
            low,
            stop,
            close,
        )
        entry = entry or bool(values["divergence_entry"])
        return entry, exit_signal

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Unexpected short or a net position without a strategy record: exit rather
            # than hold it unprotected (the strategy is long-only).
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
        self.higher_macd.reset()
        self._exit_pending = False
