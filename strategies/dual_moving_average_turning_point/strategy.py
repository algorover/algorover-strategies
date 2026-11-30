from __future__ import annotations

from datetime import timedelta
import math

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


STRATEGY_SLUG = "dual-moving-average-turning-point"


def _pine_length(value: float) -> int:
    """Convert a positive computed Pine length to an indicator period."""
    return max(1, math.floor(value))


def _pine_round(value: float) -> int:
    """Round a positive value with Pine's half-up behavior."""
    return max(1, math.floor(value + 0.5))


def simple_moving_average(values: list[float], length: int) -> float | None:
    """Return the simple average of the latest complete window."""
    if length < 1:
        raise ValueError("SMA length must be positive")
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a WMA with the greatest weight on the newest observation."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def exponential_moving_average(values: list[float], length: int) -> float | None:
    """Return a Pine-compatible EMA seeded by the first complete SMA."""
    if length < 1:
        raise ValueError("EMA length must be positive")
    if len(values) < length:
        return None
    result = sum(values[:length]) / length
    alpha = 2.0 / (length + 1.0)
    for observation in values[length:]:
        result = alpha * observation + (1.0 - alpha) * result
    return result


def volume_weighted_moving_average(
    values: list[float],
    volumes: list[float],
    length: int,
) -> float | None:
    """Return the latest volume-weighted moving average window."""
    if length < 1:
        raise ValueError("VWMA length must be positive")
    if len(values) < length or len(volumes) < length:
        return None
    window_values = values[-length:]
    window_volumes = volumes[-length:]
    total_volume = sum(window_volumes)
    if total_volume == 0.0:
        return None
    return sum(value * volume for value, volume in zip(window_values, window_volumes)) / total_volume


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return the FMZ Hull average using Pine length conversion rules."""
    half_length = _pine_length(length / 2.0)
    outer_length = _pine_round(math.sqrt(length))
    first_complete = length
    if len(values) < first_complete + outer_length - 1:
        return None
    synthetic: list[float] = []
    for end in range(first_complete, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        assert half is not None and full is not None
        synthetic.append(2.0 * half - full)
    return weighted_moving_average(synthetic, outer_length)


def moving_average(
    values: list[float],
    volumes: list[float],
    length: int,
    ma_type: str,
) -> float | None:
    """Return the selected moving average from the FMZ input options."""
    if ma_type == "SMA":
        return simple_moving_average(values, length)
    if ma_type == "EMA":
        return exponential_moving_average(values, length)
    if ma_type == "VWMA":
        return volume_weighted_moving_average(values, volumes, length)
    if ma_type == "HMA":
        return hull_moving_average(values, length)
    raise ValueError(f"Unsupported moving average type: {ma_type}")


def select_source(open_price: float, high: float, low: float, close: float, name: str) -> float:
    """Return one of the eight price sources supported by the FMZ input."""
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


class TurningPointSignal:
    """Track threshold crossings and emit only confirmed direction reversals."""

    def __init__(
        self,
        *,
        ma_length: int,
        ma_type: str,
        lookback: int,
        min_slope_magnitude: float,
    ) -> None:
        if ma_length < 1 or lookback < 1:
            raise ValueError("Moving average length and lookback must be positive")
        if min_slope_magnitude <= 0.0:
            raise ValueError("Minimum slope magnitude must be positive")
        if ma_type not in {"SMA", "EMA", "HMA", "VWMA"}:
            raise ValueError(f"Unsupported moving average type: {ma_type}")
        self.ma_length = ma_length
        self.ma_type = ma_type
        self.lookback = lookback
        self.threshold = min_slope_magnitude * 0.01
        self.sources: list[float] = []
        self.volumes: list[float] = []
        self.average_values: list[float] = []
        self.previous_roc: float | None = None
        self.is_up = False
        self.is_down = False

    def update(self, source: float, volume: float) -> str | None:
        """Return LONG, SHORT, or None after one completed source bar."""
        self.sources.append(source)
        self.volumes.append(volume)
        current_average = moving_average(
            self.sources,
            self.volumes,
            self.ma_length,
            self.ma_type,
        )
        if current_average is None:
            return None
        self.average_values.append(current_average)
        if len(self.average_values) <= self.lookback:
            return None
        previous_average = self.average_values[-1 - self.lookback]
        if previous_average == 0.0:
            return None
        roc = 100.0 * (current_average - previous_average) / previous_average
        prior_roc = self.previous_roc
        self.previous_roc = roc
        if prior_roc is None:
            return None

        was_up = self.is_up
        was_down = self.is_down
        if roc > self.threshold and prior_roc <= self.threshold:
            self.is_up = True
            self.is_down = False
        elif roc < -self.threshold and prior_roc >= -self.threshold:
            self.is_up = False
            self.is_down = True

        if self.is_up and was_down:
            return "LONG"
        if self.is_down and was_up:
            return "SHORT"
        return None


class DualMovingAverageTurningPointStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Completed-bar signal and execution configuration for FMZ 430020."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "2-HOUR-LAST-INTERNAL"
    source: str = "close"
    ma_length: PositiveInt = 25
    ma_type: str = "HMA"
    lookback: PositiveInt = 1
    min_slope_magnitude: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 6
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class DualMovingAverageTurningPointStrategy(Strategy):
    """Reverse between long and short on confirmed moving-average turns.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the legacy fixed 1-unit quantity maps to ``order_fraction``.
    A reversal no longer submits one doubled netting order: it closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMovingAverageTurningPointStrategyConfig) -> None:
        super().__init__(config)
        if config.source not in {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}:
            raise ValueError(f"Unsupported price source: {config.source}")
        if config.ma_type not in {"SMA", "EMA", "HMA", "VWMA"}:
            raise ValueError(f"Unsupported moving average type: {config.ma_type}")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("Input bar interval must match signal_bar_spec")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()

    def _new_signal(self) -> TurningPointSignal:
        """Return clean signal state for startup and engine resets."""
        return TurningPointSignal(
            ma_length=self.config.ma_length,
            ma_type=self.config.ma_type,
            lookback=self.config.lookback,
            min_slope_magnitude=self.config.min_slope_magnitude,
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
        source = select_source(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            self.config.source,
        )
        intent = self.signal.update(source, bar.volume.as_double())
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._risk_exit(bar.high.as_double(), bar.low.as_double()):
            return
        if intent is not None and not self._has_pending_orders():
            self._submit_target(intent, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already has an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_target(self, intent: str, price: float) -> None:
        """Open the managed target; a reversal closes first and opens once flat."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if intent == "LONG":
            if is_long:
                return
            side = OrderSide.BUY
        else:
            if is_short:
                return
            side = OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _risk_exit(self, high: float, low: float) -> bool:
        """Return True while the loss exit latch owns this bar."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if not (self._exit_pending or stop_hit):
            return False
        return self._latch_exit(in_position)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _quantity(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signal = self._new_signal()
