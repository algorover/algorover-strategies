from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Literal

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


STRATEGY_SLUG = "most-indicator-dual-position-adaptive-strategy"


PositionSide = Literal[-1, 0, 1]


def crossover(current_a: float, previous_a: float, current_b: float, previous_b: float) -> bool:
    """Return whether series A crossed strictly above series B."""
    return current_a > current_b and previous_a <= previous_b


def crossunder(current_a: float, previous_a: float, current_b: float, previous_b: float) -> bool:
    """Return whether series A crossed strictly below series B."""
    return current_a < current_b and previous_a >= previous_b


class PineEma:
    """Calculate an EMA seeded by the first full simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class ZeroLagEma:
    """Calculate the source ZLEMA using a floor-half-period lag."""

    def __init__(self, period: int) -> None:
        if period < 2:
            raise ValueError("period must be at least two")
        self.period = period
        self.lag = period // 2
        self.value: float | None = None
        self._prices: deque[float] = deque(maxlen=self.lag + 1)
        self._ema = PineEma(period)

    def update(self, close: float) -> float | None:
        self._prices.append(close)
        if len(self._prices) <= self.lag:
            return None
        adjusted = 2.0 * close - self._prices[0]
        self.value = self._ema.update(adjusted)
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prices.clear()
        self._ema.reset()


class ArnaudLegouxMovingAverage:
    """Calculate Pine-style ALMA from a fixed close window."""

    def __init__(self, period: int, offset: float, sigma: float) -> None:
        if period <= 0 or sigma <= 0.0:
            raise ValueError("period and sigma must be positive")
        self.period = period
        self.value: float | None = None
        self._prices: deque[float] = deque(maxlen=period)
        center = offset * (period - 1)
        width = period / sigma
        self._weights = [
            pow(2.718281828459045, -((index - center) ** 2) / (2.0 * width * width))
            for index in range(period)
        ]
        self._weight_sum = sum(self._weights)

    def update(self, close: float) -> float | None:
        self._prices.append(close)
        if len(self._prices) < self.period:
            return None
        self.value = sum(price * weight for price, weight in zip(self._prices, self._weights)) / self._weight_sum
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prices.clear()


class WilderRsi:
    """Calculate RSI with Pine's Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = (self._average_gain * (self.period - 1) + gain) / self.period
            self._average_loss = (self._average_loss * (self.period - 1) + loss) / self.period
        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            ratio = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + ratio)
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None


class SimpleMovingAverage:
    """Calculate a fixed-window simple moving average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self.value = sum(self._values) / self.period if len(self._values) == self.period else None
        return self.value

    def reset(self) -> None:
        self.value = None
        self._values.clear()


class PreviousCloseSessionVwap:
    """Calculate daily VWAP using the previous close and current volume."""

    def __init__(self) -> None:
        self.value: float | None = None
        self._previous_close: float | None = None
        self._session_date = None
        self._weighted_sum = 0.0
        self._volume_sum = 0.0

    def update(self, close: float, volume: float, ts_event: int) -> float | None:
        session_date = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._weighted_sum = 0.0
            self._volume_sum = 0.0
        if self._previous_close is not None and volume > 0.0:
            self._weighted_sum += self._previous_close * volume
            self._volume_sum += volume
            self.value = self._weighted_sum / self._volume_sum
        else:
            self.value = None
        self._previous_close = close
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._session_date = None
        self._weighted_sum = 0.0
        self._volume_sum = 0.0


@dataclass(frozen=True)
class MostUpdate:
    """Return one MOST update as value, direction, up-cross, and down-cross."""

    value: float
    direction: PositionSide
    crossed_up: bool
    crossed_down: bool


class MostLine:
    """Calculate the recursive MOST stop line from a moving average."""

    def __init__(self, percent: float) -> None:
        if percent < 0.0:
            raise ValueError("percent must not be negative")
        self.percent = percent / 100.0
        self.direction: PositionSide = 0
        self._stop_direction: PositionSide = 1
        self.value: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._previous_average: float | None = None

    def update(self, average: float) -> MostUpdate:
        raw_long = average * (1.0 - self.percent)
        raw_short = average * (1.0 + self.percent)
        previous_long = self._long_stop if self._long_stop is not None else raw_long
        previous_short = self._short_stop if self._short_stop is not None else raw_short
        long_stop = max(raw_long, previous_long) if average > previous_long else raw_long
        short_stop = min(raw_short, previous_short) if average < previous_short else raw_short
        if self._stop_direction == -1 and average > previous_short:
            self._stop_direction = 1
        elif self._stop_direction == 1 and average < previous_long:
            self._stop_direction = -1
        value = long_stop if self._stop_direction == 1 else short_stop
        crossed_up = False
        crossed_down = False
        if self.value is not None and self._previous_average is not None:
            crossed_up = crossover(average, self._previous_average, value, self.value)
            crossed_down = crossunder(average, self._previous_average, value, self.value)
        if crossed_up:
            self.direction = 1
        elif crossed_down:
            self.direction = -1
        self._long_stop = long_stop
        self._short_stop = short_stop
        self._previous_average = average
        self.value = value
        return MostUpdate(value, self.direction, crossed_up, crossed_down)

    def reset(self) -> None:
        self.direction = 0
        self._stop_direction = 1
        self.value = None
        self._long_stop = None
        self._short_stop = None
        self._previous_average = None


def entry_levels(reference_price: float, most_percent: float, second_entry_percent: float) -> tuple[float, float, float]:
    """Return take-profit, stop-loss, and second-entry prices."""
    fraction = most_percent / 100.0
    take_profit = reference_price * (1.0 + fraction / 2.0)
    stop_loss = reference_price * (1.0 - fraction)
    second_entry = stop_loss * (1.0 + second_entry_percent / 100.0)
    return take_profit, stop_loss, second_entry


def short_entry_levels(reference_price: float, most_percent: float, second_entry_percent: float) -> tuple[float, float, float]:
    """Return short take-profit, stop-loss, and second-entry prices."""
    fraction = most_percent / 100.0
    take_profit = reference_price * (1.0 - fraction / 2.0)
    stop_loss = reference_price * (1.0 + fraction)
    second_entry = stop_loss * (1.0 - second_entry_percent / 100.0)
    return take_profit, stop_loss, second_entry


def risk_exit(side: PositionSide, high: float, low: float, take_profit: float, stop_loss: float) -> bool:
    """Return whether a source fixed take-profit or stop-loss was touched."""
    if side == 1:
        return high >= take_profit or low <= stop_loss
    if side == -1:
        return low <= take_profit or high >= stop_loss
    return False


class MostIndicatorDualPositionAdaptiveConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 452357."""

    instrument_id: InstrumentId
    bar_type: BarType
    most_percent_long: PositiveFloat = 3.4
    most_percent_short: PositiveFloat = 3.4
    long_ma_period: PositiveInt = 20
    short_ma_period: PositiveInt = 20
    main_zlema_period: PositiveInt = 20
    alma_period: PositiveInt = 96
    alma_offset: PositiveFloat = 8.0
    alma_sigma: PositiveFloat = 0.6185
    vwap_rsi_period: PositiveInt = 20
    vwap_smoothing_period: PositiveInt = 9
    first_entry_percent: PositiveFloat = 51.0
    second_entry_allocation_percent: PositiveFloat = 49.0
    second_entry_distance_percent: PositiveFloat = 0.9
    enable_long_vwap_filter: bool = True
    enable_short_vwap_filter: bool = True
    auto_trend_mode: bool = True
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 0.0005
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0006


@dataclass(frozen=True)
class PendingEntry:
    """Carry the side of a source signal delayed by one confirmed bar."""

    side: PositionSide


class MostIndicatorDualPositionAdaptiveStrategy(Strategy):
    """Trade delayed dual-sided MOST signals with two-stage fixed risk.

    Strategy Refactor V3: the source fixed bot budget (50 USDT x leverage 2 per full
    allocation) maps to ``order_fraction`` of ``initial_capital x leverage``. Each of the
    two source legs (first and second allocation, halved by the trend mode) is one managed
    capital-fraction decision with that bounded ``strategy_size_multiplier`` and the Runtime
    exposure snapshot, so the second leg counts the filled first leg. At most two legs per
    position (source bound). An opposite signal or delayed entry closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    take-profit/stop levels latch reduce-only closes until flat; after a restart they are
    rebuilt from the actual average entry (no further add), and a net position without a
    strategy position record is closed.
    """

    def __init__(self, config: MostIndicatorDualPositionAdaptiveConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        legs = (config.first_entry_percent + config.second_entry_allocation_percent) / 100.0
        if config.first_entry_percent > 100.0 or config.second_entry_allocation_percent > 100.0:
            raise ValueError("entry allocation percents must be <= 100")
        if config.order_fraction * legs > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x combined leg allocation exceeds exposure envelope")
        for name in ("most_percent_long", "most_percent_short"):
            if not 0.1 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        if not 0.0 < config.second_entry_distance_percent < 100.0:
            raise ValueError("second_entry_distance_percent must be in (0, 100)")
        self.instrument: Instrument | None = None
        self.long_zlema = ZeroLagEma(config.long_ma_period)
        self.short_zlema = ZeroLagEma(config.short_ma_period)
        self.main_zlema = ZeroLagEma(config.main_zlema_period)
        self.alma = ArnaudLegouxMovingAverage(config.alma_period, config.alma_offset, config.alma_sigma)
        self.long_most = MostLine(config.most_percent_long)
        self.short_most = MostLine(config.most_percent_short)
        self.vwap = PreviousCloseSessionVwap()
        self.vwap_rsi = WilderRsi(config.vwap_rsi_period)
        self.vwap_sma = SimpleMovingAverage(config.vwap_smoothing_period)
        self._main_direction: PositionSide = 0
        self._previous_main_zlema: float | None = None
        self._previous_alma: float | None = None
        self._pending_entry: PendingEntry | None = None
        self._side: PositionSide = 0
        self._reference_price: float | None = None
        self._second_entry_submitted = False
        self._previous_low: float | None = None
        self._previous_high: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[PositionSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        long_average = self.long_zlema.update(close)
        short_average = self.short_zlema.update(close)
        main_average = self.main_zlema.update(close)
        alma = self.alma.update(close)
        vwap = self.vwap.update(close, volume, bar.ts_event)
        smoothed_rsi = None
        if vwap is not None:
            rsi = self.vwap_rsi.update(vwap)
            if rsi is not None:
                smoothed_rsi = self.vwap_sma.update(rsi)

        if main_average is not None and alma is not None:
            if self._previous_main_zlema is not None and self._previous_alma is not None:
                if crossover(main_average, self._previous_main_zlema, alma, self._previous_alma):
                    self._main_direction = 1
                elif crossunder(main_average, self._previous_main_zlema, alma, self._previous_alma):
                    self._main_direction = -1
            self._previous_main_zlema = main_average
            self._previous_alma = alma

        long_update = self.long_most.update(long_average) if long_average is not None else None
        short_update = self.short_most.update(short_average) if short_average is not None else None
        long_signal = False
        short_signal = False
        if long_update is not None:
            long_continuation = not self.config.auto_trend_mode or self._main_direction == 1
            long_signal = (
                (long_update.direction == 1 and low > long_update.value)
                if long_continuation
                else (long_update.crossed_up and low > long_update.value)
            )
            if self.config.enable_long_vwap_filter:
                long_signal = smoothed_rsi is not None and long_signal and smoothed_rsi > 70.0
        if short_update is not None:
            short_continuation = not self.config.auto_trend_mode or self._main_direction == -1
            short_signal = (
                (short_update.direction == -1 and high < short_update.value)
                if short_continuation
                else (short_update.crossed_down and high < short_update.value)
            )
            if self.config.enable_short_vwap_filter:
                short_signal = smoothed_rsi is not None and short_signal and 10.0 <= smoothed_rsi < 30.0

        if allow_orders:
            self._apply_orders(
                high=high,
                low=low,
                close=close,
                pending=self._pending_entry,
                long_signal=long_signal,
                short_signal=short_signal,
            )
        self._pending_entry = PendingEntry(1) if long_signal else PendingEntry(-1) if short_signal else None
        self._previous_low = low
        self._previous_high = high

    def _apply_orders(
        self,
        *,
        high: float,
        low: float,
        close: float,
        pending: PendingEntry | None,
        long_signal: bool,
        short_signal: bool,
    ) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and not self._exit_pending and self._risk_exit_hit(
            high, low, is_long=is_long,
        )
        if risk_hit:
            self._reset_lifecycle()
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            in_position = False

        closing = False
        if (self._side == 1 and short_signal) or (self._side == -1 and long_signal):
            self._close_position()
            closing = True
        if pending is not None and pending.side != self._side:
            if in_position:
                # Close first; the delayed entry opens only once actually flat.
                self._deferred_entry = (pending.side, close)
                if not closing:
                    self._close_position()
            elif not self._has_pending():
                self._submit_entry(pending.side, close)
            return
        if self._side == 0 or self._reference_price is None or not in_position:
            return
        if self._side == 1:
            _, _, second_entry = entry_levels(
                self._reference_price,
                self.config.most_percent_long,
                self.config.second_entry_distance_percent,
            )
            second_cross = self._previous_low is not None and crossunder(low, self._previous_low, second_entry, second_entry)
        else:
            _, _, second_entry = short_entry_levels(
                self._reference_price,
                self.config.most_percent_short,
                self.config.second_entry_distance_percent,
            )
            second_cross = self._previous_high is not None and crossover(high, self._previous_high, second_entry, second_entry)
        if second_cross and not self._second_entry_submitted and not self._has_pending():
            self._submit_second_entry()

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source fixed take-profit/stop; rebuilt from the actual average entry when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        side: PositionSide = 1 if is_long else -1
        if self._side != side or self._reference_price is None:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            # Restart or lost lifecycle: rebuild levels from the actual fill, no further add.
            self._side = side
            self._reference_price = entry
            self._second_entry_submitted = True
        if side == 1:
            take_profit, stop_loss, _ = entry_levels(
                self._reference_price,
                self.config.most_percent_long,
                self.config.second_entry_distance_percent,
            )
        else:
            take_profit, stop_loss, _ = short_entry_levels(
                self._reference_price,
                self.config.most_percent_short,
                self.config.second_entry_distance_percent,
            )
        return risk_exit(side, high, low, take_profit, stop_loss)

    def _leg_multiplier(self, side: PositionSide, allocation_percent: float, *, second: bool) -> float:
        """Return the source leg allocation (percent, halved by trend mode) as a bounded multiplier."""
        trend_matches = not self.config.auto_trend_mode or self._main_direction == side
        divisor = 1.0
        if (not second and trend_matches) or (second and not trend_matches):
            divisor = 2.0
        return allocation_percent / 100.0 / divisor

    def _submit_entry(self, side: PositionSide, reference_price: float) -> None:
        """Submit the delayed first entry using the execution bar close as reference."""
        self._reference_price = reference_price
        multiplier = self._leg_multiplier(side, self.config.first_entry_percent, second=False)
        if self._submit_market(side, reference_price, multiplier):
            self._side = side
            self._second_entry_submitted = False
        else:
            self._reference_price = None

    def _submit_second_entry(self) -> None:
        """Submit the source second allocation after its threshold crossover."""
        assert self._reference_price is not None
        multiplier = self._leg_multiplier(
            self._side,
            self.config.second_entry_allocation_percent,
            second=True,
        )
        if self._submit_market(self._side, self._reference_price, multiplier):
            self._second_entry_submitted = True

    def _submit_market(self, side: PositionSide, price: float, multiplier: float) -> bool:
        """Submit one managed opening leg and return whether an order was created."""
        quantity = self._qty(price, multiplier)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _reset_lifecycle(self) -> None:
        self._side = 0
        self._reference_price = None
        self._second_entry_submitted = False

    def _close_position(self) -> None:
        """Close all strategy positions before resetting the source lifecycle."""
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_lifecycle()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(side, price)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, multiplier: float = 1.0):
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
                strategy_size_multiplier=multiplier,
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
        self.long_zlema.reset()
        self.short_zlema.reset()
        self.main_zlema.reset()
        self.alma.reset()
        self.long_most.reset()
        self.short_most.reset()
        self.vwap.reset()
        self.vwap_rsi.reset()
        self.vwap_sma.reset()
        self._main_direction = 0
        self._previous_main_zlema = None
        self._previous_alma = None
        self._pending_entry = None
        self._side = 0
        self._reference_price = None
        self._second_entry_submitted = False
        self._previous_low = None
        self._previous_high = None
        self._exit_pending = False
        self._deferred_entry = None
