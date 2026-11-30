from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import cos, pi

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "low-frequency-fourier-trend-ma"


class _ExponentialMovingAverage:
    """Maintain a Pine-compatible recursively seeded EMA."""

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


class _LinearRegression:
    """Return Pine linreg values from a rolling chronological window."""

    def __init__(self, length: int, offset: int) -> None:
        self._length = length
        self._offset = offset
        self._values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._length:
            return None
        x_mean = (self._length - 1) / 2.0
        y_mean = sum(self._values) / self._length
        denominator = sum((x - x_mean) ** 2 for x in range(self._length))
        slope = sum(
            (x - x_mean) * (y - y_mean)
            for x, y in enumerate(self._values)
        ) / denominator
        intercept = y_mean - slope * x_mean
        return intercept + slope * (self._length - 1 - self._offset)

    def reset(self) -> None:
        self._values.clear()


class _FourierTrendSignals:
    """Calculate the three source Fourier components and their optional EMAs."""

    def __init__(
        self,
        slow_period: int,
        medium_period: int,
        fast_period: int,
        lookback: int,
        slow_sinusoid: int,
        medium_sinusoid: int,
        fast_sinusoid: int,
        use_ma: bool,
        use_linear_regression: bool,
        linear_regression_length: int,
        linear_regression_offset: int,
    ) -> None:
        self._lookback = lookback
        self._sinusoids = (slow_sinusoid, medium_sinusoid, fast_sinusoid)
        self._sources: deque[float] = deque(maxlen=lookback)
        self._averages = tuple(
            _ExponentialMovingAverage(period)
            for period in (slow_period, medium_period, fast_period)
        )
        self._use_ma = use_ma
        self._use_linear_regression = use_linear_regression
        self._regressions = tuple(
            _LinearRegression(linear_regression_length, linear_regression_offset)
            for _ in range(3)
        )

    def update(self, source: float, close: float) -> tuple[float, float, float] | None:
        """Return slow, medium, and fast values, or None during warm-up."""
        self._sources.append(source)
        if len(self._sources) < self._lookback:
            return None

        newest_first = tuple(reversed(self._sources))
        transformed: list[float] = []
        for sinusoid in self._sinusoids:
            real = sum(
                value * cos(2.0 * pi * sinusoid * index / self._lookback)
                for index, value in enumerate(newest_first)
            )
            scale = 1.0 if sinusoid in (0, self._lookback // 2) else 2.0
            transformed.append(close + scale * real / self._lookback)

        values = tuple(
            average.update(value) if self._use_ma else value
            for average, value in zip(self._averages, transformed)
        )
        if not self._use_linear_regression:
            return values

        regressed = tuple(
            regression.update(value)
            for regression, value in zip(self._regressions, values)
        )
        if any(value is None for value in regressed):
            return None
        return float(regressed[0]), float(regressed[1]), float(regressed[2])

    def reset(self) -> None:
        self._sources.clear()
        for average in self._averages:
            average.reset()
        for regression in self._regressions:
            regression.reset()


def _source_value(bar: Bar, source: str) -> float:
    """Return the configured Pine price source from one closed bar."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    values = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close + close) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    return values[source]


def _signal_side(values: tuple[float, float, float], close: float) -> str | None:
    """Return the FMZ target side from slow, medium, and fast values."""
    slow, medium, fast = values
    if fast > medium and close > slow:
        return "long"
    if fast < medium and close < slow:
        return "short"
    return None


class LowFrequencyFourierTrendMaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    source: str = "close"
    slow_ma_period: PositiveInt = 200
    medium_ma_period: PositiveInt = 20
    fast_ma_period: PositiveInt = 5
    use_ma: bool = True
    slow_sinusoid: PositiveInt = 1
    medium_sinusoid: PositiveInt = 2
    fast_sinusoid: PositiveInt = 3
    use_linear_regression: bool = False
    linear_regression_length: PositiveInt = 13
    linear_regression_offset: int = 0
    lookback_period: PositiveInt = 64
    take_profit_points: float = 0.0
    stop_loss_points: float = 0.0
    trailing_stop_points: float = 0.0
    trailing_stop_offset_points: float = 0.0
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class LowFrequencyFourierTrendMaStrategy(Strategy):
    """Trade the FMZ Fourier-filtered EMA trend state on closed bars.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A target-side change closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders (the legacy
    single netting order that added the open quantity is gone). The source point-based
    take-profit, stop and trailing exits and an added ``stop_loss_pct`` loss exit (not
    in the source) are checked on completed bars from the actual average entry price of
    the cached position (restart-safe); a breach cancels open orders and closes
    reduce-only through a persistent latch until actually flat with nothing pending,
    with no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (legacy trade_notional
    10000 mapped to order_fraction 0.1), close-then-open reversal, avg-fill exits and
    exit latch.
    """

    def __init__(self, config: LowFrequencyFourierTrendMaStrategyConfig) -> None:
        super().__init__(config)
        if config.source not in {
            "open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"
        }:
            raise ValueError(f"Unsupported source: {config.source}")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        for name in ("take_profit_points", "stop_loss_points", "trailing_stop_points",
                     "trailing_stop_offset_points"):
            if getattr(config, name) < 0.0:
                raise ValueError(f"{name} must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _FourierTrendSignals(
            config.slow_ma_period,
            config.medium_ma_period,
            config.fast_ma_period,
            config.lookback_period,
            config.slow_sinusoid,
            config.medium_sinusoid,
            config.fast_sinusoid,
            config.use_ma,
            config.use_linear_regression,
            config.linear_regression_length,
            config.linear_regression_offset,
        )
        self._trailing_active = False
        self._trailing_extreme: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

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
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        values = self._update_signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._risk_exit_touched(bar, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if values is None or self._has_pending():
            return
        close = bar.close.as_double()
        side = _signal_side(values, close)
        if side is None or (side == "long" and is_long) or (side == "short" and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._trailing_active = False
        self._trailing_extreme = None
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def on_position_opened(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._trailing_active = False
            self._trailing_extreme = None

    def _update_signals(self, bar: Bar) -> tuple[float, float, float] | None:
        return self._signals.update(
            _source_value(bar, self.config.source),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _risk_exit_touched(self, bar: Bar, *, is_long: bool) -> bool:
        """Source point exits plus the added percent stop, from the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        high = bar.high.as_double()
        low = bar.low.as_double()
        pct = float(self.config.stop_loss_pct)
        if is_long and low * 100.0 <= entry * (100.0 - pct):
            return True
        if not is_long and high * 100.0 >= entry * (100.0 + pct):
            return True
        tick = self.instrument.price_increment.as_double()
        direction = 1.0 if is_long else -1.0
        favorable = high if direction > 0 else low
        adverse = low if direction > 0 else high
        if self.config.take_profit_points >= 1.0:
            target = entry + direction * self.config.take_profit_points * tick
            if (direction > 0 and favorable >= target) or (direction < 0 and favorable <= target):
                return True
        if self.config.stop_loss_points >= 1.0:
            stop = entry - direction * self.config.stop_loss_points * tick
            if (direction > 0 and adverse <= stop) or (direction < 0 and adverse >= stop):
                return True
        if self.config.trailing_stop_points >= 1.0 and self.config.trailing_stop_offset_points >= 1.0:
            activation = entry + direction * self.config.trailing_stop_points * tick
            if (direction > 0 and favorable >= activation) or (direction < 0 and favorable <= activation):
                self._trailing_active = True
            if self._trailing_active:
                previous = self._trailing_extreme if self._trailing_extreme is not None else favorable
                self._trailing_extreme = max(previous, favorable) if direction > 0 else min(previous, favorable)
                trail = self._trailing_extreme - direction * self.config.trailing_stop_offset_points * tick
                if (direction > 0 and adverse <= trail) or (direction < 0 and adverse >= trail):
                    return True
        return False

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

    def _enter(self, side: str, price: float) -> None:
        if price <= 0.0:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._trailing_active = False
        self._trailing_extreme = None
        self._exit_pending = False
        self._deferred_entry = None
