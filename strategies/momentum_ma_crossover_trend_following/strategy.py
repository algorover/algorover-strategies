from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderRma:
    """Calculate Pine Script's RMA with a simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add a non-null observation and return the initialized RMA."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineWma:
    """Calculate Pine Script's linearly weighted moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.denominator = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        """Return the weighted average after the source window is full."""
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(weight * item for weight, item in enumerate(self.values, start=1)) / self.denominator


class PineEma:
    """Calculate Pine Script's EMA after a simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None
        self.alpha = 2.0 / (period + 1)

    def update(self, value: float) -> float | None:
        """Return the EMA after enough observations initialize it."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class PineSma:
    """Calculate a fixed-window simple moving average."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)
        self.period = period

    def update(self, value: float) -> float | None:
        """Return the simple average after the window is full."""
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period


class PineHma:
    """Calculate the source Hull moving average from three Pine-style WMAs."""

    def __init__(self, period: int) -> None:
        self.half = PineWma(max(1, period // 2))
        self.full = PineWma(period)
        self.final = PineWma(max(1, round(sqrt(period))))

    def update(self, value: float) -> float | None:
        """Return the HMA once the nested weighted windows are initialized."""
        half = self.half.update(value)
        full = self.full.update(value)
        if half is None or full is None:
            return None
        return self.final.update(2.0 * half - full)


class SourceMovingAverage:
    """Select one of the three moving-average implementations exposed by the source."""

    def __init__(self, average_type: str, period: int) -> None:
        implementations = {
            "SMA": PineSma,
            "EMA": PineEma,
            "HMA": PineHma,
        }
        try:
            self.average = implementations[average_type](period)
        except KeyError as exc:
            raise ValueError(f"Unsupported moving average type: {average_type}") from exc

    def update(self, value: float) -> float | None:
        """Return the selected moving average's current value."""
        return self.average.update(value)


class PineAdx:
    """Reproduce the source directional movement and ADX calculations."""

    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self.true_range = WilderRma(di_length)
        self.plus_movement = WilderRma(di_length)
        self.minus_movement = WilderRma(di_length)
        self.adx = WilderRma(adx_smoothing)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return ADX when both directional movement stages are initialized."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            upward = high - self.previous_high  # type: ignore[operator]
            downward = self.previous_low - low  # type: ignore[operator]
            plus_dm = upward if upward > downward and upward > 0.0 else 0.0
            minus_dm = downward if downward > upward and downward > 0.0 else 0.0

        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        if smoothed_range == 0.0:
            plus_di = 0.0
            minus_di = 0.0
        else:
            plus_di = 100.0 * smoothed_plus / smoothed_range
            minus_di = 100.0 * smoothed_minus / smoothed_range
        directional_sum = plus_di + minus_di
        dx = 100.0 * abs(plus_di - minus_di) / (1.0 if directional_sum == 0.0 else directional_sum)
        return self.adx.update(dx)


@dataclass(frozen=True)
class SignalDecision:
    """Describe the source's entry direction and momentum exit flags for one bar."""

    entry_side: str | None
    close_long: bool
    close_short: bool


class SignalEngine:
    """Evaluate source-compatible signals on completed four-hour bars."""

    def __init__(
        self,
        ma1_length: int,
        ma1_type: str,
        ma2_length: int,
        ma2_type: str,
        di_length: int,
        adx_smoothing: int,
        adx_threshold: float,
        lookback: int,
        trend_strength: float,
    ) -> None:
        self.ma1 = SourceMovingAverage(ma1_type, ma1_length)
        self.ma2 = SourceMovingAverage(ma2_type, ma2_length)
        self.adx = PineAdx(di_length, adx_smoothing)
        self.adx_threshold = adx_threshold
        self.lookback = lookback
        self.roc_values: deque[float] = deque(maxlen=lookback + 1)
        self.previous_roc: float | None = None
        self.trend_threshold = trend_strength * 0.01
        self.ma1_up = False
        self.ma1_down = False

    def update(self, open_price: float, high: float, low: float, close: float) -> SignalDecision:
        """Return entry and exit flags after consuming one source bar."""
        fast = self.ma1.update(open_price)
        slow = self.ma2.update(open_price)
        adx = self.adx.update(high, low, close)
        strong_trend = adx is not None and adx > self.adx_threshold
        entry_side: str | None = None
        if fast is not None and slow is not None and strong_trend:
            if fast > slow:
                entry_side = "LONG"
            elif fast < slow:
                entry_side = "SHORT"

        previous_up = self.ma1_up
        previous_down = self.ma1_down
        current_roc: float | None = None
        if fast is not None:
            self.roc_values.append(fast)
            if len(self.roc_values) > self.lookback and self.roc_values[0] != 0.0:
                current_roc = 100.0 * (self.roc_values[-1] - self.roc_values[0]) / self.roc_values[0]

        if current_roc is not None and self.previous_roc is not None:
            if self.previous_roc <= self.trend_threshold < current_roc:
                self.ma1_up = True
                self.ma1_down = False
            if self.previous_roc >= -self.trend_threshold > current_roc:
                self.ma1_up = False
                self.ma1_down = True
        if current_roc is not None:
            self.previous_roc = current_roc

        return SignalDecision(
            entry_side=entry_side,
            close_long=strong_trend and self.ma1_down and previous_up,
            close_short=strong_trend and self.ma1_up and previous_down,
        )


STRATEGY_SLUG = "momentum-ma-crossover-trend-following"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


class MomentumMaCrossoverTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 430023."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma1_length: PositiveInt = 5
    ma1_type: str = "HMA"
    ma2_length: PositiveInt = 7
    ma2_type: str = "HMA"
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    lookback: PositiveInt = 1
    trend_strength: PositiveFloat = 2.0
    warmup_days: PositiveInt = 6
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.06431905
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.07718286


class MomentumMaCrossoverTrendFollowingStrategy(Strategy):
    """Bar-based migration of the FMZ HMA, ADX, and momentum strategy.

    Strategy Refactor V3: the legacy fixed ``trade_size`` (0.01 BTC) is replaced by the
    shared capital-fraction decision with the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens the new side only once ``on_position_closed``
    proves the account flat with nothing pending (same bar only). Momentum exits and
    the added ``stop_loss_pct`` loss exit from the actual average fill cancel open
    orders and latch reduce-only closes until actually flat.
    """

    def __init__(self, config: MomentumMaCrossoverTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not STOP_LOSS_PCT_MIN <= float(config.stop_loss_pct) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_pct must be within [0.1, 99.99]")
        if int(config.bar_type.spec.timedelta.total_seconds()) != 4 * 60 * 60:
            raise ValueError("bar_type must use the source four-hour timeframe")
        if config.ma1_type not in {"SMA", "EMA", "HMA"}:
            raise ValueError("ma1_type must be SMA, EMA, or HMA")
        if config.ma2_type not in {"SMA", "EMA", "HMA"}:
            raise ValueError("ma2_type must be SMA, EMA, or HMA")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Build an empty source-compatible signal engine."""
        return SignalEngine(
            ma1_length=self.config.ma1_length,
            ma1_type=self.config.ma1_type,
            ma2_length=self.config.ma2_length,
            ma2_type=self.config.ma2_type,
            di_length=self.config.di_length,
            adx_smoothing=self.config.adx_smoothing,
            adx_threshold=self.config.adx_threshold,
            lookback=self.config.lookback,
            trend_strength=self.config.trend_strength,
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
        decision = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit()
            return
        if (decision.close_long and is_long) or (decision.close_short and is_short):
            self._latch_exit()
            return
        close = bar.close.as_double()
        if decision.entry_side == "LONG" and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif decision.entry_side == "SHORT" and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update source indicators and return the current decision structure."""
        return self.signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, checked on completed bars.

        A net position without a strategy position record (e.g. after a restart) has no
        recoverable entry, so it is treated as hit and closed rather than left unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry = None
