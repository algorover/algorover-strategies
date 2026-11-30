from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor
from math import sqrt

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


STRATEGY_SLUG = "price-crossing-moving-average-trend-following-strategy"


class PriceCrossingMovingAverageTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the one-hour price and moving-average crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "HMA"
    ma_length: PositiveInt = 100
    source: str = "close"
    tolerance_pct: float = 0.0
    short_only: bool = False
    warmup_days: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00077


class _RollingMean:
    """Maintain an SMA over a fixed number of values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period

    def reset(self) -> None:
        self._values.clear()


class _WeightedMovingAverage:
    """Maintain a WMA where the newest value receives the largest weight."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._denominator = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        numerator = sum(weight * item for weight, item in enumerate(self._values, start=1))
        return numerator / self._denominator

    def reset(self) -> None:
        self._values.clear()


class _ExponentialMovingAverage:
    """Calculate Pine-style EMA values seeded by the first source value."""

    def __init__(self, period: int) -> None:
        self._alpha = 2.0 / (period + 1.0)
        self._value: float | None = None

    def update(self, value: float) -> float:
        if self._value is None:
            self._value = value
        else:
            self._value = self._alpha * value + (1.0 - self._alpha) * self._value
        return self._value

    def reset(self) -> None:
        self._value = None


class _RunningMovingAverage:
    """Calculate Pine RMA with an SMA seed and alpha equal to one over length."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed = _RollingMean(period)
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        if self._value is None:
            seeded = self._seed.update(value)
            if seeded is None:
                return None
            self._value = seeded
        else:
            self._value = (value + (self.period - 1) * self._value) / self.period
        return self._value

    def reset(self) -> None:
        self._seed.reset()
        self._value = None


class _VolumeWeightedMovingAverage:
    """Maintain the ratio of rolling price-volume and volume sums."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[tuple[float, float]] = deque(maxlen=period)

    def update(self, value: float, volume: float = 1.0) -> float | None:
        self._values.append((value, volume))
        if len(self._values) < self.period:
            return None
        total_volume = sum(item_volume for _, item_volume in self._values)
        if total_volume == 0:
            return None
        return sum(item * item_volume for item, item_volume in self._values) / total_volume

    def reset(self) -> None:
        self._values.clear()


class _HullMovingAverage:
    """Calculate HMA as WMA of the doubled half-length WMA minus the full WMA."""

    def __init__(self, period: int) -> None:
        half_period = floor(period / 2 + 0.5)
        root_period = floor(sqrt(period) + 0.5)
        self._half = _WeightedMovingAverage(max(1, half_period))
        self._full = _WeightedMovingAverage(period)
        self._root = _WeightedMovingAverage(max(1, root_period))

    def update(self, value: float, volume: float = 1.0) -> float | None:
        del volume
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)

    def reset(self) -> None:
        self._half.reset()
        self._full.reset()
        self._root.reset()


class _TripleExponentialMovingAverage:
    """Calculate TEMA from three successively smoothed EMA series."""

    def __init__(self, period: int) -> None:
        self._first = _ExponentialMovingAverage(period)
        self._second = _ExponentialMovingAverage(period)
        self._third = _ExponentialMovingAverage(period)

    def update(self, value: float, volume: float = 1.0) -> float:
        del volume
        first = self._first.update(value)
        second = self._second.update(first)
        third = self._third.update(second)
        return 3.0 * (first - second) + third

    def reset(self) -> None:
        self._first.reset()
        self._second.reset()
        self._third.reset()


class _MovingAverage:
    """Dispatch updates to the moving-average formula selected by the FMZ input."""

    def __init__(self, ma_type: str, period: int) -> None:
        factories = {
            "SMA": _RollingMean,
            "EMA": _ExponentialMovingAverage,
            "WMA": _WeightedMovingAverage,
            "HMA": _HullMovingAverage,
            "VWMA": _VolumeWeightedMovingAverage,
            "RMA": _RunningMovingAverage,
            "TEMA": _TripleExponentialMovingAverage,
        }
        factory = factories.get(ma_type)
        if factory is None:
            raise ValueError(f"Unsupported moving average type: {ma_type}")
        self._indicator = factory(period)
        self._uses_volume = ma_type == "VWMA"

    def update(self, value: float, volume: float) -> float | None:
        if self._uses_volume:
            return self._indicator.update(value, volume)
        return self._indicator.update(value)

    def reset(self) -> None:
        self._indicator.reset()


class _CrossSignal:
    """Track prior values and emit the source crossover direction."""

    def __init__(self, tolerance_pct: float) -> None:
        self._factor = tolerance_pct / 100.0
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None

    def update(self, close: float, moving_average: float | None) -> int:
        """Return 1 for an upper crossover, -1 for a lower crossunder, or 0."""
        if moving_average is None:
            return 0
        upper = moving_average * (1.0 + self._factor)
        lower = moving_average * (1.0 - self._factor)
        previous_close = self._previous_close
        previous_upper = self._previous_upper
        previous_lower = self._previous_lower
        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower
        if previous_close is None or previous_upper is None or previous_lower is None:
            return 0
        if previous_close <= previous_upper and close > upper:
            return 1
        if previous_close >= previous_lower and close < lower:
            return -1
        return 0

    def reset(self) -> None:
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None


class PriceCrossingMovingAverageTrendFollowingStrategy(Strategy):
    """Trade price crossovers of a configurable moving-average tolerance band.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the fixed one-unit
    ``trade_size``). A signal against an open position closes reduce-only first and opens
    only in ``on_position_closed`` once flat with nothing pending (the port closed and
    opened in the same bar). The source has no loss exit, so ``stop_loss_pct`` closes when a
    completed bar breaches that distance from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits latch
    until flat with nothing pending.
    """

    _SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: PriceCrossingMovingAverageTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.source not in self._SOURCES:
            raise ValueError(f"Unsupported price source: {config.source}")
        if config.tolerance_pct < 0:
            raise ValueError("Tolerance percentage cannot be negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._moving_average = _MovingAverage(config.ma_type, config.ma_length)
        self._cross_signal = _CrossSignal(config.tolerance_pct)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    @staticmethod
    def _source_value(source: str, open_: float, high: float, low: float, close: float) -> float:
        """Return the selected Pine source value for one OHLC bar."""
        values = {
            "close": close,
            "high": high,
            "low": low,
            "open": open_,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + 2.0 * close) / 4.0,
            "ohlc4": (open_ + high + low + close) / 4.0,
        }
        return values[source]

    def _advance_values(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> int:
        """Update indicators and return the crossover direction for one completed bar."""
        source_value = self._source_value(self.config.source, open_, high, low, close)
        moving_average = self._moving_average.update(source_value, volume)
        return self._cross_signal.update(close, moving_average)

    def _advance_bar(self, bar: Bar) -> int:
        return self._advance_values(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._advance_bar(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction == 0 or self._has_pending():
            return
        close = bar.close.as_double()
        if direction < 0:
            self._target_side(OrderSide.SELL, close, is_long=is_long, is_short=is_short)
        elif self.config.short_only:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        else:
            self._target_side(OrderSide.BUY, close, is_long=is_long, is_short=is_short)

    def _target_side(self, side: OrderSide, price: float, *, is_long: bool, is_short: bool) -> None:
        """Reverse an opposite position (close first) or open the requested target."""
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._flip(side, price)
        else:
            self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._moving_average.reset()
        self._cross_signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
