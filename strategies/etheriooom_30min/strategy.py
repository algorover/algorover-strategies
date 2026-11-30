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
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    """Calculate an EMA after seeding it with a complete simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one value and return the current EMA when it is ready."""
        if value is None:
            return None
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class PineRma:
    """Calculate Pine's Wilder moving average with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Add one value and return the current Wilder average when ready."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (value + (self.period - 1.0) * self.value) / self.period
        return self.value


class RollingSma:
    """Maintain a fixed-size simple moving average."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)
        self.period = period

    def update(self, value: float | None) -> float | None:
        """Return the average only after a complete window exists."""
        if value is None:
            return None
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period


class MasanakamuraAdx:
    """Reproduce the source smoothed DMI and SMA-based ADX variant."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.smoothed_range = 0.0
        self.smoothed_plus = 0.0
        self.smoothed_minus = 0.0
        self.previous_high = 0.0
        self.previous_low = 0.0
        self.previous_close = 0.0
        self.adx = RollingSma(period)

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        """Return ``(plus_di, minus_di, adx)`` once the ADX window is ready."""
        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        high_change = high - self.previous_high
        low_change = self.previous_low - low
        plus_dm = max(high_change, 0.0) if high_change > low_change else 0.0
        minus_dm = max(low_change, 0.0) if low_change > high_change else 0.0
        self.smoothed_range += true_range - self.smoothed_range / self.period
        self.smoothed_plus += plus_dm - self.smoothed_plus / self.period
        self.smoothed_minus += minus_dm - self.smoothed_minus / self.period
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close

        if self.smoothed_range == 0.0:
            plus_di = minus_di = 0.0
        else:
            plus_di = 100.0 * self.smoothed_plus / self.smoothed_range
            minus_di = 100.0 * self.smoothed_minus / self.smoothed_range
        total = plus_di + minus_di
        dx = 0.0 if total == 0.0 else 100.0 * abs(plus_di - minus_di) / total
        adx = self.adx.update(dx)
        if adx is None:
            return None
        return plus_di, minus_di, adx


class RangeFilter:
    """Track the source double-smoothed range filter using HL2 values."""

    def __init__(self, period: int, multiplier: float) -> None:
        self.first = PineEma(period)
        self.second = PineEma(period * 2 - 1)
        self.multiplier = multiplier
        self.previous_source: float | None = None
        self.filtered: float | None = None
        self.upward = 0
        self.downward = 0

    def update(self, source: float) -> tuple[float, float, int, int] | None:
        """Return ``(range, filter, up_count, down_count)`` when ready."""
        change = None if self.previous_source is None else abs(source - self.previous_source)
        self.previous_source = source
        average_range = self.first.update(change)
        smooth_range = self.second.update(average_range)
        if smooth_range is None:
            return None
        smooth_range *= self.multiplier
        previous = source if self.filtered is None else self.filtered
        if source > previous:
            filtered = previous if source - smooth_range < previous else source - smooth_range
        else:
            filtered = previous if source + smooth_range > previous else source + smooth_range
        if filtered > previous:
            self.upward += 1
            self.downward = 0
        elif filtered < previous:
            self.upward = 0
            self.downward += 1
        self.filtered = filtered
        return smooth_range, filtered, self.upward, self.downward


class RollingVwma:
    """Maintain the source volume-weighted moving average."""

    def __init__(self, period: int) -> None:
        self.values: deque[tuple[float, float]] = deque(maxlen=period)
        self.period = period

    def update(self, price: float, volume: float) -> float | None:
        """Return the VWMA after the full price-volume window is available."""
        self.values.append((price, volume))
        if len(self.values) < self.period:
            return None
        total_volume = sum(item[1] for item in self.values)
        if total_volume == 0.0:
            return None
        return sum(price_value * volume_value for price_value, volume_value in self.values) / total_volume


class StochasticScalp:
    """Evaluate the source smoothed stochastic threshold crossings."""

    def __init__(self, length: int, smoothing: int, lower: float, upper: float) -> None:
        self.length = length
        self.highs: deque[float] = deque(maxlen=length)
        self.lows: deque[float] = deque(maxlen=length)
        self.smoothing = RollingSma(smoothing)
        self.lower = lower
        self.upper = upper
        self.previous_k: float | None = None

    def update(self, close: float, high: float, low: float) -> tuple[bool, bool]:
        """Return ``(long_cross, short_cross)`` for one completed bar."""
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.length:
            return False, False
        highest = max(self.highs)
        lowest = min(self.lows)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        k = self.smoothing.update(raw)
        if k is None:
            return False, False
        long_cross = self.previous_k is not None and self.previous_k >= self.upper and k < self.upper
        short_cross = self.previous_k is not None and self.previous_k <= self.lower and k > self.lower
        self.previous_k = k
        return long_cross, short_cross


@dataclass(frozen=True)
class SignalDecision:
    """Represent the source entry direction and an active percentage exit."""

    direction: str | None
    exit_reason: str | None


class SignalEngine:
    """Evaluate all order-affecting calculations from the FMZ source."""

    def __init__(
        self,
        adx_length: int,
        adx_threshold: float,
        range_period: int,
        range_multiplier: float,
        jma_length: int,
        macd_fast_length: int,
        macd_slow_length: int,
        macd_signal_length: int,
        ma_length: int,
        volume_length: int,
        volume_trigger: float,
        rsi_length: int,
        mfi_length: int,
        stochastic_length: int,
        stochastic_smoothing: int,
        stochastic_lower: float,
        stochastic_upper: float,
        take_profit_pct: float,
        stop_loss_pct: float,
    ) -> None:
        self.adx = MasanakamuraAdx(adx_length)
        self.adx_threshold = adx_threshold
        self.range_filter = RangeFilter(range_period, range_multiplier)
        self.close_history: deque[float] = deque(maxlen=jma_length + 1)
        self.jma_length = jma_length
        self.macd_fast = PineEma(macd_fast_length)
        self.macd_slow = PineEma(macd_slow_length)
        self.macd_signal = RollingSma(macd_signal_length)
        self.vwma = RollingVwma(ma_length)
        self.previous_vwma: float | None = None
        self.volume_average = PineEma(volume_length)
        self.volume_trigger = volume_trigger
        self.rsi_up = PineRma(rsi_length)
        self.rsi_down = PineRma(rsi_length)
        self.previous_close: float | None = None
        self.mfi_upper: deque[float] = deque(maxlen=mfi_length)
        self.mfi_lower: deque[float] = deque(maxlen=mfi_length)
        self.mfi_length = mfi_length
        self.previous_hlc3: float | None = None
        self.stochastic = StochasticScalp(
            stochastic_length,
            stochastic_smoothing,
            stochastic_lower,
            stochastic_upper,
        )
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.position_direction: str | None = None
        self.entry_price: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> SignalDecision:
        """Return the signal and exit state derived from one completed 30-minute bar."""
        exit_reason = self._exit_reason(high, low)
        hl2 = (high + low) / 2.0
        hlc3 = (high + low + close) / 3.0
        adx_values = self.adx.update(high, low, close)
        range_values = self.range_filter.update(hl2)

        self.close_history.append(close)
        jma_signal: int | None = None
        if len(self.close_history) == self.jma_length + 1:
            lagged = self.close_history[0]
            jma_signal = 1 if close > lagged else -1 if close < lagged else 0

        fast = self.macd_fast.update(hl2)
        slow = self.macd_slow.update(hl2)
        macd = None if fast is None or slow is None else fast - slow
        macd_signal = self.macd_signal.update(macd)

        vwma = self.vwma.update(hl2, volume)
        ma_speed: float | None = None
        if vwma is not None and self.previous_vwma not in (None, 0.0):
            ma_speed = (vwma / self.previous_vwma - 1.0) * 100.0
        if vwma is not None:
            self.previous_vwma = vwma

        average_volume = self.volume_average.update(volume)
        volume_good = average_volume is not None and volume > self.volume_trigger * average_volume
        change = 0.0 if self.previous_close is None else close - self.previous_close
        self.previous_close = close
        average_up = self.rsi_up.update(max(change, 0.0))
        average_down = self.rsi_down.update(max(-change, 0.0))
        rsi: float | None = None
        if average_up is not None and average_down is not None:
            if average_down == 0.0:
                rsi = 100.0
            elif average_up == 0.0:
                rsi = 0.0
            else:
                rsi = 100.0 - 100.0 / (1.0 + average_up / average_down)

        hlc3_change = 0.0 if self.previous_hlc3 is None else hlc3 - self.previous_hlc3
        self.previous_hlc3 = hlc3
        self.mfi_upper.append(volume * hlc3 if hlc3_change > 0.0 else 0.0)
        self.mfi_lower.append(volume * hlc3 if hlc3_change < 0.0 else 0.0)
        mfi: float | None = None
        if len(self.mfi_upper) == self.mfi_length:
            upper_sum = sum(self.mfi_upper)
            lower_sum = sum(self.mfi_lower)
            if lower_sum == 0.0:
                raw_mfi = 100.0
            elif upper_sum == 0.0:
                raw_mfi = 0.0
            else:
                raw_mfi = 100.0 - 100.0 / (1.0 + upper_sum / lower_sum)
            mfi = (raw_mfi - 50.0) * 3.0

        scalp_long, scalp_short = self.stochastic.update(close, high, low)
        ready = (
            adx_values is not None
            and range_values is not None
            and jma_signal is not None
            and macd is not None
            and macd_signal is not None
            and ma_speed is not None
            and rsi is not None
            and mfi is not None
        )
        basic_long = basic_short = False
        if ready:
            plus_di, minus_di, adx = adx_values
            smooth_range, filtered, upward, downward = range_values
            basic_long = (
                plus_di > minus_di
                and adx > self.adx_threshold
                and high > filtered + smooth_range
                and upward > 0
                and jma_signal > 0
                and macd > macd_signal
                and ma_speed > 0.0
                and volume_good
                and rsi < 70.0
                and mfi > 1.0
            )
            basic_short = (
                plus_di < minus_di
                and adx > self.adx_threshold
                and low < filtered - smooth_range
                and downward > 0
                and jma_signal < 0
                and macd < macd_signal
                and ma_speed < 0.0
                and volume_good
                and rsi > 30.0
                and mfi < -1.0
            )
        direction = "LONG" if basic_long or scalp_long else "SHORT" if basic_short or scalp_short else None
        return SignalDecision(direction, exit_reason)

    def record_entry(self, direction: str, price: float) -> None:
        """Record the reference price (actual average entry) for the percentage exits."""
        self.position_direction = direction
        self.entry_price = price

    def record_exit(self) -> None:
        """Clear the logical position after an exit or reversal."""
        self.position_direction = None
        self.entry_price = None

    def _exit_reason(self, high: float, low: float) -> str | None:
        """Apply stop priority when both bar extremes cross an exit level."""
        if self.position_direction is None or self.entry_price is None:
            return None
        if self.position_direction == "LONG":
            target = self.entry_price * (1.0 + self.take_profit_pct / 100.0)
            # Scaled by 100 so an exact boundary touch is not lost to float rounding.
            if low * 100.0 <= self.entry_price * (100.0 - self.stop_loss_pct):
                return "STOP_LOSS"
            if high >= target:
                return "TAKE_PROFIT"
        else:
            target = self.entry_price * (1.0 - self.take_profit_pct / 100.0)
            if high * 100.0 >= self.entry_price * (100.0 + self.stop_loss_pct):
                return "STOP_LOSS"
            if low <= target:
                return "TAKE_PROFIT"
        return None


STRATEGY_SLUG = "etheriooom-30min"


class Etheriooom30MinConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 376259 30-minute strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 19
    adx_threshold: PositiveFloat = 16.0
    range_period: PositiveInt = 35
    range_multiplier: PositiveFloat = 0.2
    jma_length: PositiveInt = 31
    macd_fast_length: PositiveInt = 13
    macd_slow_length: PositiveInt = 19
    macd_signal_length: PositiveInt = 19
    ma_length: PositiveInt = 61
    volume_length: PositiveInt = 61
    volume_trigger: PositiveFloat = 1.1
    rsi_length: PositiveInt = 50
    mfi_length: PositiveInt = 58
    stochastic_length: PositiveInt = 12
    stochastic_smoothing: PositiveInt = 72
    stochastic_lower: PositiveFloat = 42.0
    stochastic_upper: PositiveFloat = 67.0
    take_profit_pct: PositiveFloat = 1.9
    stop_loss_pct: PositiveFloat = 8.1
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.064
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class Etheriooom30Min(Strategy):
    """Bar-based migration of the FMZ EtHEriOOOm 30-minute strategy.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 0.01 BTC order maps to ``order_fraction``).
    The source percentage stop-loss and take-profit are measured from the actual average
    entry price of the open position (rebuilt from ``avg_px_open`` after a restart); either
    exit cancels open orders and closes reduce-only through a latch until actually flat.
    An opposite signal closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exits from the actual average entry and exit latch.
    """

    def __init__(self, config: Etheriooom30MinConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 30 * 60:
            raise ValueError("bar_type must use the source 30-minute timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Build a fresh signal engine from the immutable configuration."""
        return SignalEngine(
            adx_length=self.config.adx_length,
            adx_threshold=self.config.adx_threshold,
            range_period=self.config.range_period,
            range_multiplier=self.config.range_multiplier,
            jma_length=self.config.jma_length,
            macd_fast_length=self.config.macd_fast_length,
            macd_slow_length=self.config.macd_slow_length,
            macd_signal_length=self.config.macd_signal_length,
            ma_length=self.config.ma_length,
            volume_length=self.config.volume_length,
            volume_trigger=self.config.volume_trigger,
            rsi_length=self.config.rsi_length,
            mfi_length=self.config.mfi_length,
            stochastic_length=self.config.stochastic_length,
            stochastic_smoothing=self.config.stochastic_smoothing,
            stochastic_lower=self.config.stochastic_lower,
            stochastic_upper=self.config.stochastic_upper,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        recorded = self._sync_entry_reference(is_long=is_long, is_short=is_short)
        decision = self._update_signal(bar)
        exit_now = in_position and (not recorded or decision.exit_reason is not None)
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if decision.direction is None or self._has_pending():
            return
        if decision.direction == "LONG" and not is_long:
            side = OrderSide.BUY
        elif decision.direction == "SHORT" and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _sync_entry_reference(self, *, is_long: bool, is_short: bool) -> bool:
        """Anchor the percentage exits on the actual average entry of the open position.

        Returns False when a net position has no strategy position record to anchor on.
        """
        if not (is_long or is_short):
            self.signals.record_exit()
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            self.signals.record_exit()
            return False
        self.signals.record_entry("LONG" if is_long else "SHORT", float(positions[0].avg_px_open))
        return True

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update every calculation from one completed source bar."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry = None
