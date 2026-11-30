from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def rainbow_signal(
    previous_oscillator: float,
    previous_upper: float,
    previous_lower: float,
    oscillator: float,
    upper: float,
    lower: float,
) -> tuple[bool, bool]:
    """Return the Pine long and short signals in that order."""
    long_signal = previous_oscillator < previous_lower and oscillator > lower
    short_signal = previous_oscillator > previous_upper and oscillator < upper
    return long_signal, short_signal


class _MovingAverage:
    """Incremental Pine-compatible EMA, SMA, RMA, or WMA."""

    def __init__(self, period: int, ma_type: str) -> None:
        self.period = period
        self.ma_type = ma_type
        self._values: deque[float] = deque(maxlen=period)
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        if self.ma_type == "EMA":
            alpha = 2.0 / (self.period + 1.0)
            self._value = value if self._value is None else alpha * value + (1.0 - alpha) * self._value
            return self._value

        self._values.append(value)
        if self.ma_type == "RMA":
            if self._value is None:
                if len(self._values) < self.period:
                    return None
                self._value = sum(self._values) / self.period
            else:
                self._value = (self._value * (self.period - 1) + value) / self.period
            return self._value

        if len(self._values) < self.period:
            return None
        if self.ma_type == "SMA":
            return sum(self._values) / self.period
        if self.ma_type == "WMA":
            denominator = self.period * (self.period + 1) / 2
            return sum((index + 1) * item for index, item in enumerate(self._values)) / denominator
        raise ValueError(f"Unsupported moving average type: {self.ma_type}")


class _CascadeSmoother:
    def __init__(self, samples: int, ma_type: str, period: int) -> None:
        self._averages = [_MovingAverage(period, ma_type) for _ in range(samples)]

    def update(self, value: float) -> float | None:
        result: float | None = value
        for average in self._averages:
            if result is None:
                return None
            result = average.update(result)
        return result


class _Rsi:
    def __init__(self, period: int) -> None:
        self._previous: float | None = None
        self._up = _MovingAverage(period, "RMA")
        self._down = _MovingAverage(period, "RMA")

    def update(self, value: float) -> float | None:
        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
        average_up = self._up.update(max(change, 0.0))
        average_down = self._down.update(max(-change, 0.0))
        if average_up is None or average_down is None:
            return None
        if average_down == 0.0:
            return 100.0
        if average_up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_up / average_down)


@dataclass(frozen=True)
class _RainbowPoint:
    oscillator: float
    upper: float
    lower: float


class _RainbowCalculator:
    """Calculate the oscillator and outer dynamic levels from completed bars."""

    def __init__(self, config: RainbowOscillatorConfig) -> None:
        self._config = config
        period = int(config.oscillator_period)
        self._rsi = _Rsi(period)
        self._cci_values: deque[float] = deque(maxlen=period)
        self._highs: deque[float] = deque(maxlen=40)
        self._lows: deque[float] = deque(maxlen=40)
        self._oscillator = _CascadeSmoother(
            int(config.oscillator_samples),
            config.oscillator_ma_type,
            int(config.oscillator_ma_period),
        )
        self._upper = _CascadeSmoother(
            int(config.level_samples),
            config.level_ma_type,
            int(config.level_period),
        )
        self._lower = _CascadeSmoother(
            int(config.level_samples),
            config.level_ma_type,
            int(config.level_period),
        )
        self._previous_magic: float | None = None
        self._last_upper = 0.0
        self._last_lower = 0.0

    def update(self, high: float, low: float, close: float) -> _RainbowPoint | None:
        rsi = self._rsi.update(close)
        self._cci_values.append(close)
        self._highs.append(high)
        self._lows.append(low)
        if rsi is None or len(self._cci_values) < self._cci_values.maxlen or len(self._highs) < 40:
            return None

        cci_basis = sum(self._cci_values) / len(self._cci_values)
        mean_deviation = sum(abs(item - cci_basis) for item in self._cci_values) / len(self._cci_values)
        cci = 0.0 if mean_deviation == 0.0 else (close - cci_basis) / (0.015 * mean_deviation)
        highest = max(self._highs)
        lowest = min(self._lows)
        stochastic = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        magic = (
            float(self._config.cci_weight) * cci
            + float(self._config.rsi_weight) * (rsi - 50.0)
            + (1.0 - float(self._config.cci_weight) - float(self._config.rsi_weight))
            * (stochastic - 50.0)
        )

        previous_magic = self._previous_magic if self._previous_magic is not None else magic
        if magic > 0.0:
            self._last_upper = max(magic, previous_magic)
        else:
            self._last_upper = max(0.0, self._last_upper) * float(self._config.level_redundant)
        if magic <= 0.0:
            self._last_lower = min(magic, previous_magic)
        else:
            self._last_lower = min(0.0, self._last_lower) * float(self._config.level_redundant)
        self._previous_magic = magic

        oscillator = self._oscillator.update(magic)
        upper_base = self._upper.update(magic if magic >= 0.0 else self._last_upper)
        lower_base = self._lower.update(magic if magic <= 0.0 else self._last_lower)
        if oscillator is None or upper_base is None or lower_base is None:
            return None
        return _RainbowPoint(
            oscillator=oscillator,
            upper=upper_base * 2.0 + float(self._config.level_offset),
            lower=lower_base * 2.0 - float(self._config.level_offset),
        )


STRATEGY_SLUG = "rainbow-oscillator"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class RainbowOscillatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_weight: float = 0.33
    cci_weight: float = 0.33
    oscillator_period: int = 24
    oscillator_ma_period: int = 4
    oscillator_samples: int = 1
    oscillator_ma_type: str = "SMA"
    level_period: int = 18
    level_offset: int = 0
    level_redundant: float = 0.99
    level_samples: int = 3
    level_ma_type: str = "RMA"
    take_profit_pct: float = 7.5
    stop_loss_pct: float = 3.5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24
    warmup_days: int = 7


class RainbowOscillator(Strategy):
    """Trade reversals through the outer Rainbow Oscillator levels.

    The FMZ source declares take-profit and stop-loss inputs but never uses them
    in an exit order; positions otherwise remain open until an opposite signal,
    matching the executable Pine logic. ``take_profit_pct`` stays declared-only.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    ``notional_fraction`` balance allocation). An opposite signal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The source's declared-but-unused
    ``stop_loss_pct`` input (preset 3.5) is now executed as the V3 loss exit: it
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending; it is restart-safe because it reads
    ``avg_px_open`` from the cache.
    """

    def __init__(self, config: RainbowOscillatorConfig) -> None:
        super().__init__(config)
        self._validate_config(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._calculator = _RainbowCalculator(config)
        self._previous_point: _RainbowPoint | None = None

    @staticmethod
    def _validate_config(config: RainbowOscillatorConfig) -> None:
        if not 0.0 <= config.rsi_weight <= 1.0 or not 0.0 <= config.cci_weight <= 1.0:
            raise ValueError("Indicator weights must be between zero and one")
        if config.rsi_weight + config.cci_weight > 1.0:
            raise ValueError("The RSI and CCI weights must not exceed one in total")
        if config.oscillator_period < 4 or config.oscillator_ma_period < 1 or config.level_period < 2:
            raise ValueError("Indicator periods are outside the FMZ input ranges")
        if config.oscillator_samples not in range(5) or config.level_samples not in range(5):
            raise ValueError("Smoothing samples must be between zero and four")
        if config.oscillator_ma_type not in {"EMA", "SMA", "RMA", "WMA"}:
            raise ValueError("Unsupported oscillator moving average type")
        if config.level_ma_type not in {"EMA", "SMA", "RMA", "WMA"}:
            raise ValueError("Unsupported level moving average type")
        if not 0.0 <= config.level_redundant <= 1.0 or config.level_offset < 0:
            raise ValueError("Dynamic level parameters are outside the FMZ input ranges")
        if config.take_profit_pct < 0.8 or config.stop_loss_pct < 0.8:
            raise ValueError("Declared exit percentages are outside the FMZ input ranges")
        if config.warmup_days < 1:
            raise ValueError("Execution parameters must be positive and bounded")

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        point = self._calculator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        previous = self._previous_point
        if point is not None:
            self._previous_point = point
        if not trade or previous is None or point is None:
            return False, False
        return rainbow_signal(
            previous.oscillator,
            previous.upper,
            previous.lower,
            point.oscillator,
            point.upper,
            point.lower,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self._calculator = _RainbowCalculator(self.config)
        self._previous_point = None
