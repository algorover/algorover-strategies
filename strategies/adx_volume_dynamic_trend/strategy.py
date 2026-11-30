from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class WilderRma:
    """Calculate Pine Script's RMA while ignoring unavailable observations."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the current average when initialized."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineDmi:
    """Maintain the directional movement values produced by Pine ta.dmi."""

    def __init__(self, di_period: int, adx_period: int) -> None:
        self.true_range = WilderRma(di_period)
        self.plus_movement = WilderRma(di_period)
        self.minus_movement = WilderRma(di_period)
        self.adx = WilderRma(adx_period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        """Return ``(plus_di, minus_di, adx)`` after all RMA seeds are ready."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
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
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        denominator = smoothed_range if smoothed_range != 0.0 else 1.0
        plus_di = 100.0 * smoothed_plus / denominator
        minus_di = 100.0 * smoothed_minus / denominator
        directional_sum = plus_di + minus_di
        dx_denominator = directional_sum if directional_sum != 0.0 else 1.0
        adx = self.adx.update(100.0 * abs(plus_di - minus_di) / dx_denominator)
        if adx is None:
            return None
        return plus_di, minus_di, adx


class SignalEngine:
    """Evaluate the original DMI and relative-volume entry conjunctions."""

    def __init__(
        self,
        adx_length: int,
        adx_threshold: float,
        volume_length: int,
        volume_multiplier: float,
    ) -> None:
        self.dmi = PineDmi(adx_length, adx_length)
        self.adx_threshold = adx_threshold
        self.volume_length = volume_length
        self.volume_multiplier = volume_multiplier
        self.volumes: deque[float] = deque(maxlen=volume_length)

    def update(self, high: float, low: float, close: float, volume: float) -> str | None:
        """Return the source direction for a completed bar, or no signal."""
        values = self.dmi.update(high, low, close)
        self.volumes.append(volume)
        if values is None or len(self.volumes) < self.volume_length:
            return None
        plus_di, minus_di, adx = values
        average_volume = sum(self.volumes) / self.volume_length
        high_volume = volume > average_volume * self.volume_multiplier
        if adx > self.adx_threshold and plus_di > minus_di and high_volume:
            return "LONG"
        if adx > self.adx_threshold and minus_di > plus_di and high_volume:
            return "SHORT"
        return None


class AdxVolumeDynamicTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 471664 ADX and volume strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 21
    adx_threshold: PositiveFloat = 26.0
    volume_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.8
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 2


class AdxVolumeDynamicTrend(Strategy):
    """Faithful bar-based migration of FMZ strategy 471664."""

    def __init__(self, config: AdxVolumeDynamicTrendConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        self.instrument: Instrument | None = None
        self.signals = SignalEngine(
            adx_length=config.adx_length,
            adx_threshold=config.adx_threshold,
            volume_length=config.volume_length,
            volume_multiplier=config.volume_multiplier,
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
        direction = self._update_signal(bar)
        if direction is None or self._has_pending_orders():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction == "LONG" and is_long) or (direction == "SHORT" and is_short):
            return
        if is_long or is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_entry(direction, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Update indicators from one completed source bar and return its direction."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, direction: str, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx_volume_dynamic_trend", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_volume_dynamic_trend", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL, quantity=quantity, reduce_only=False))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = SignalEngine(
            adx_length=self.config.adx_length,
            adx_threshold=self.config.adx_threshold,
            volume_length=self.config.volume_length,
            volume_multiplier=self.config.volume_multiplier,
        )
