from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection

SignalSide = Literal[-1, 0, 1]


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible WMA, or None until a complete window exists."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return the source's WMA-built HMA with integer half and square-root lengths."""
    if length < 1:
        raise ValueError("HMA length must be positive")
    half_length = max(1, length // 2)
    root_length = max(1, math.floor(math.sqrt(length)))
    if len(values) < length + root_length - 1:
        return None
    synthetic: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        assert half is not None and full is not None
        synthetic.append(2.0 * half - full)
    return weighted_moving_average(synthetic, root_length)


class WilderAverage:
    """Track Pine's RMA seed and recursive updates."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class VolumeRsi:
    """Track the 14-period RSI used by the optional volume charger."""

    def __init__(self, length: int) -> None:
        self.previous: float | None = None
        self.gains = WilderAverage(length)
        self.losses = WilderAverage(length)

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        average_gain = self.gains.update(max(change, 0.0))
        average_loss = self.losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


class AdaptiveHullSignal:
    """Convert completed OHLCV bars into the source's edge-triggered LONG or SHORT signal."""

    def __init__(
        self,
        *,
        charger: str,
        min_length: int,
        max_length: int,
        flat_threshold: int,
        adapt_pct: float,
    ) -> None:
        if charger not in {"Volatility", "Volume"}:
            raise ValueError(f"Unsupported charger: {charger}")
        if min_length > max_length:
            raise ValueError("min_length cannot exceed max_length")
        self.charger = charger
        self.min_length = min_length
        self.max_length = max_length
        self.flat_threshold = flat_threshold
        self.adapt_pct = adapt_pct
        self.dynamic_length = (min_length + max_length) / 2.0
        capacity = max_length + math.floor(math.sqrt(max_length)) + 4
        self.sources: deque[float] = deque(maxlen=capacity)
        self.highs: deque[float] = deque(maxlen=34)
        self.lows: deque[float] = deque(maxlen=34)
        self.hma_synthetic: deque[float | None] = deque(
            maxlen=math.floor(math.sqrt(max_length)),
        )
        self.hma_values: deque[float | None] = deque(maxlen=3)
        self.previous_close: float | None = None
        self.atr14 = WilderAverage(14)
        self.atr46 = WilderAverage(46)
        self.volume_rsi = VolumeRsi(14)
        self.volume_rsi_values: deque[float] = deque(maxlen=32)
        self.previous_up = False
        self.previous_down = False

    def update(
        self,
        *,
        source: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> str | None:
        """Return a new edge signal; the first tuple field is not carried across bars."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(true_range, abs(high - self.previous_close), abs(low - self.previous_close))
        self.previous_close = close
        atr14 = self.atr14.update(true_range)
        atr46 = self.atr46.update(true_range)

        volume_rsi = self.volume_rsi.update(volume)
        volume_hma = None
        if volume_rsi is not None:
            self.volume_rsi_values.append(volume_rsi)
            volume_hma = hull_moving_average(list(self.volume_rsi_values), 10)

        high_volatility = atr14 is not None and atr46 is not None and atr14 > atr46
        volume_break = volume_hma is not None and volume_hma > 49.0
        plugged = volume_break if self.charger == "Volume" else high_volatility
        if plugged:
            self.dynamic_length = max(self.min_length, self.dynamic_length * (1.0 - self.adapt_pct))
        else:
            self.dynamic_length = min(self.max_length, self.dynamic_length * (1.0 + self.adapt_pct))

        self.sources.append(source)
        self.highs.append(high)
        self.lows.append(low)
        dynamic_hma = self._update_dynamic_hma()
        self.hma_values.append(dynamic_hma)
        if dynamic_hma is None or len(self.highs) < 34 or len(self.hma_values) < 3:
            return None
        if any(value is None for value in self.hma_values):
            return None

        price_range = max(self.highs) - min(self.lows)
        if price_range == 0.0 or source == 0.0:
            return None
        slope_range = 25.0 / price_range * min(self.lows)
        older_hma = self.hma_values[0]
        current_hma = self.hma_values[-1]
        assert older_hma is not None and current_hma is not None
        delta = (older_hma - current_hma) / source * slope_range
        angle = round(180.0 * math.acos(1.0 / math.sqrt(1.0 + delta * delta)) / math.pi)
        slope = -angle if delta > 0.0 else angle
        up = slope >= self.flat_threshold and plugged
        down = slope <= -self.flat_threshold and plugged
        signal = "LONG" if up and not self.previous_up else "SHORT" if down and not self.previous_down else None
        self.previous_up = up
        self.previous_down = down
        return signal

    def _update_dynamic_hma(self) -> float | None:
        """Preserve each bar's inner-WMA value before applying the current outer length."""
        length = int(self.dynamic_length)
        half = weighted_moving_average(list(self.sources), max(1, length // 2))
        full = weighted_moving_average(list(self.sources), length)
        synthetic = None if half is None or full is None else 2.0 * half - full
        self.hma_synthetic.append(synthetic)
        root_length = max(1, math.floor(math.sqrt(length)))
        window = list(self.hma_synthetic)[-root_length:]
        if len(window) < root_length or any(value is None for value in window):
            return None
        return weighted_moving_average([value for value in window if value is not None], root_length)


def source_price(bar: Bar, name: str) -> float:
    """Return one of the price sources exposed by the FMZ input."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    sources = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close * 2.0) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class AdaptiveHullMovingAverageConfig(ManagedStrategyConfig, frozen=True):
    """FMZ 365902 adaptive HMA execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    charger: str = "Volatility"
    source: str = "close"
    min_length: PositiveInt = 172
    max_length: PositiveInt = 233
    flat_threshold: PositiveInt = 17
    adapt_pct: PositiveFloat = 0.03141
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 672
    warmup_days: PositiveInt = 7


class AdaptiveHullMovingAverage(Strategy):
    """Trade the first positive or negative adaptive-HMA trend bar from FMZ 365902."""

    def __init__(self, config: AdaptiveHullMovingAverageConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._entry_price = 0.0
        self._hold_bars = 0

    def _new_signal(self) -> AdaptiveHullSignal:
        """Return a fresh signal state for startup and engine resets."""
        return AdaptiveHullSignal(
            charger=self.config.charger,
            min_length=self.config.min_length,
            max_length=self.config.max_length,
            flat_threshold=self.config.flat_threshold,
            adapt_pct=self.config.adapt_pct,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        side = self.signal.update(
            source=source_price(bar, self.config.source),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        if not allow_orders:
            return
        current_side = self._current_side()
        if current_side != 0:
            self._hold_bars += 1
            if self._risk_exit(bar.close.as_double(), is_long=(current_side == 1)):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
                return
        if side is None or self._has_pending_orders():
            return
        target: SignalSide = 1 if side == "LONG" else -1
        if target == current_side:
            return
        self._submit_entry(target, current_side, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _size_entry(self, target: SignalSide, current_side: SignalSide, price: float):
        """Size the desired new target against the live V3 exposure snapshot."""
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            target_quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=target_quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
            exit_quantity = 0.0
            quantity = target_quantity
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-hull-moving-average",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-hull-moving-average",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": target_quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "reversal_exit_quantity": exit_quantity,
                "submitted_quantity": quantity.as_double(),
            },
        )
        return quantity

    def _submit_entry(self, target: SignalSide, current_side: SignalSide, price: float) -> None:
        """Submit a managed target; Runtime owns reversal exposure gating."""
        quantity = self._size_entry(target, current_side, price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        self._mark_entry(price)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._clear_risk_state()
