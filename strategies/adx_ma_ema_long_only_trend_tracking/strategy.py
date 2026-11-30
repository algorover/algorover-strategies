from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class WilderRma:
    """Calculate Pine Script's RMA from completed observations."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Add one observation and return the RMA after its SMA seed is ready."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class SimpleMovingAverage:
    """Calculate an arithmetic moving average over completed closes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        """Return the average once the configured window is full."""
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period


class ExponentialMovingAverage:
    """Calculate Pine Script's EMA using its recursive first-value seed."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Add one close and return the current EMA."""
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class AdxMaEmaSignalEngine:
    """Calculate the source ADX, SMA, EMA, and literal long-only signals."""

    def __init__(self, adx_smoothing: int, di_length: int, ma_period: int, ema_period: int) -> None:
        self.true_range = WilderRma(di_length)
        self.plus_movement = WilderRma(di_length)
        self.minus_movement = WilderRma(di_length)
        self.adx_average = WilderRma(adx_smoothing)
        self.ma = SimpleMovingAverage(ma_period)
        self.ema = ExponentialMovingAverage(ema_period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.previous_adx: float | None = None

    def update(self, high: float, low: float, close: float) -> str | None:
        """Return ENTER_LONG, EXIT_LONG, or None after one completed source bar."""
        ma_value = self.ma.update(close)
        ema_value = self.ema.update(close)

        if self.previous_close is None:
            true_range = high - low
            plus_dm = 0.0
            minus_dm = 0.0
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            up = high - self.previous_high  # type: ignore[operator]
            down = self.previous_low - low  # type: ignore[operator]
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close

        current_adx: float | None = None
        if smoothed_range is not None and smoothed_plus is not None and smoothed_minus is not None:
            if smoothed_range == 0.0:
                plus_di = 0.0
                minus_di = 0.0
            else:
                plus_di = 100.0 * smoothed_plus / smoothed_range
                minus_di = 100.0 * smoothed_minus / smoothed_range
            denominator = plus_di + minus_di
            dx = abs(plus_di - minus_di) / (1.0 if denominator == 0.0 else denominator)
            current_adx = self.adx_average.update(100.0 * dx)

        if current_adx is None or self.previous_adx is None or ma_value is None:
            if current_adx is not None:
                self.previous_adx = current_adx
            return None

        adx_rising = current_adx > self.previous_adx
        adx_falling = current_adx < self.previous_adx
        self.previous_adx = current_adx
        if adx_rising and close > ma_value and close > ema_value:
            return "ENTER_LONG"
        if adx_falling or close < ma_value or close < ema_value:
            return "EXIT_LONG"
        return None


class AdxMaEmaLongOnlyTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 440314 daily long-only trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    ma_period: PositiveInt = 50
    ema_period: PositiveInt = 50
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 60


class AdxMaEmaLongOnlyTrendTracking(Strategy):
    """Bar-based migration of the FMZ 440314 long-only strategy."""

    def __init__(self, config: AdxMaEmaLongOnlyTrendTrackingConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source daily timeframe")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()

    def _new_signal_engine(self) -> AdxMaEmaSignalEngine:
        """Build a clean signal engine from the configured source parameters."""
        return AdxMaEmaSignalEngine(
            adx_smoothing=self.config.adx_smoothing,
            di_length=self.config.di_length,
            ma_period=self.config.ma_period,
            ema_period=self.config.ema_period,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        if signal is None or self._has_pending_orders():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if signal == "ENTER_LONG" and not is_long:
            self._submit_long_entry(bar.close.as_double())
        elif signal == "EXIT_LONG" and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_signal(self, bar: Bar) -> str | None:
        """Update indicators from one completed daily bar and return the source action."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_long_entry(self, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx_ma_ema_long_only_trend_tracking", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_ma_ema_long_only_trend_tracking", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity, reduce_only=False))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
