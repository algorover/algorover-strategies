from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "double-vwap-oscillation-breakthrough"


class _WilderRma:
    """Return Pine-compatible Wilder averages after a simple-average seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._pending.append(value)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value


class _PineAdx:
    """Replicate the source's separate DI length and ADX smoothing."""

    def __init__(self, di_length: int, smoothing: int) -> None:
        self._plus_rma = _WilderRma(di_length)
        self._minus_rma = _WilderRma(di_length)
        self._tr_rma = _WilderRma(di_length)
        self._adx_rma = _WilderRma(smoothing)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_high is None or self._prev_low is None or self._prev_close is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        plus = self._plus_rma.update(plus_dm)
        minus = self._minus_rma.update(minus_dm)
        smoothed_range = self._tr_rma.update(true_range)
        if plus is None or minus is None or smoothed_range is None:
            return None
        plus_di = 0.0 if smoothed_range == 0.0 else 100.0 * plus / smoothed_range
        minus_di = 0.0 if smoothed_range == 0.0 else 100.0 * minus / smoothed_range
        total = plus_di + minus_di
        dx = 0.0 if total == 0.0 else 100.0 * abs(plus_di - minus_di) / total
        self.value = self._adx_rma.update(dx)
        return self.value


class _AnchoredVwap:
    """Return volume-weighted mean and population deviation for one anchor."""

    def __init__(self) -> None:
        self._anchor_key: tuple[int, ...] | None = None
        self._sum_volume = 0.0
        self._sum_source_volume = 0.0
        self._sum_source_squared_volume = 0.0

    def update(
        self,
        source: float,
        volume: float,
        anchor_key: tuple[int, ...],
    ) -> tuple[float, float] | None:
        if anchor_key != self._anchor_key:
            self._anchor_key = anchor_key
            self._sum_volume = 0.0
            self._sum_source_volume = 0.0
            self._sum_source_squared_volume = 0.0
        self._sum_volume += volume
        self._sum_source_volume += source * volume
        self._sum_source_squared_volume += source * source * volume
        if self._sum_volume <= 0.0:
            return None
        mean = self._sum_source_volume / self._sum_volume
        variance = max(0.0, self._sum_source_squared_volume / self._sum_volume - mean * mean)
        return mean, sqrt(variance)


@dataclass(frozen=True)
class _SignalState:
    """Hold the values needed to verify entry direction without engine state."""

    low: float
    high: float
    close: float
    lower_outer: float
    upper_outer: float
    previous_low: float | None
    previous_high: float | None
    previous_lower_outer: float | None
    previous_upper_outer: float | None
    adx: float | None
    ema: float | None


def entry_signals(
    state: _SignalState,
    *,
    adx_threshold: float,
    ema_filter_enabled: bool,
) -> tuple[bool, bool]:
    """Return ``(long, short)`` using the source's band re-entry direction."""
    ready = (
        state.previous_low is not None
        and state.previous_high is not None
        and state.previous_lower_outer is not None
        and state.previous_upper_outer is not None
        and state.adx is not None
        and (state.ema is not None or not ema_filter_enabled)
    )
    if not ready or state.adx >= adx_threshold:
        return False, False
    crossed_lower = (
        state.previous_low >= state.previous_lower_outer
        and state.low < state.lower_outer
        and state.close > state.lower_outer
    )
    crossed_upper = (
        state.previous_high <= state.previous_upper_outer
        and state.high > state.upper_outer
        and state.close < state.upper_outer
    )
    long_allowed = not ema_filter_enabled or state.close > state.ema
    short_allowed = not ema_filter_enabled or state.close < state.ema
    return crossed_lower and long_allowed, crossed_upper and short_allowed


def trailing_stop(
    *,
    is_long: bool,
    entry_price: float,
    run_up: float,
    stop_loss_fraction: float,
    start_trailing_fraction: float,
    trail_fraction: float,
) -> float:
    """Return the fixed or activated trailing stop for the current side."""
    if is_long:
        fixed = entry_price * (1.0 - stop_loss_fraction)
        return run_up * (1.0 - trail_fraction) if run_up > entry_price * (1.0 + start_trailing_fraction) else fixed
    fixed = entry_price * (1.0 + stop_loss_fraction)
    return run_up * (1.0 + trail_fraction) if run_up < entry_price * (1.0 - start_trailing_fraction) else fixed


class DoubleVwapOscillationBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    anchor_period: str = "Session"
    vwap_source: str = "close"
    inner_multiplier: PositiveFloat = 1.0
    outer_multiplier: PositiveFloat = 2.0
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 40.0
    stop_loss_percent: PositiveFloat = 2.0
    take_profit_percent: PositiveFloat = 6.0
    long_entry_limit_lookback: PositiveInt = 1
    short_entry_limit_lookback: PositiveInt = 1
    start_trailing_after_percent: PositiveFloat = 3.0
    trail_behind_percent: PositiveFloat = 2.0
    close_early_if_crosses_outer_band: bool = False
    enable_ema_filter: bool = True
    ema_filter_length: PositiveInt = 300
    ema_filter_source: str = "hl2"
    use_time_session_filter: bool = False
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DoubleVwapOscillationBreakthrough(Strategy):
    """Hourly double-VWAP range re-entry strategy from FMZ strategy 432973.

    The source enters long after the low crosses below the lower outer band and
    closes back inside, with the mirrored setup for shorts. ADX must be below
    its threshold, while the enabled EMA filter selects the permitted side.

    Opening GTC limit orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (legacy full-balance ``notional_fraction`` 1.0 maps
    to ``order_fraction`` 1.0). An opposite signal closes the open position reduce-only
    first and defers the new limit entry until ``on_position_closed`` proves the account
    flat with no pending orders. The source stop/target/trailing exit, and a position
    without an entry reference (restart or external), cancel open orders and latch
    reduce-only closes until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip and
    exit latch.
    """

    _SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}
    _ANCHORS = {"Session", "Week", "Month", "Quarter", "Year"}

    def __init__(self, config: DoubleVwapOscillationBreakthroughConfig) -> None:
        super().__init__(config)
        if config.anchor_period not in self._ANCHORS:
            raise ValueError("anchor_period must be Session, Week, Month, Quarter, or Year")
        if config.vwap_source not in self._SOURCES or config.ema_filter_source not in self._SOURCES:
            raise ValueError("price source is unsupported")
        if config.inner_multiplier >= config.outer_multiplier:
            raise ValueError("inner_multiplier must be less than outer_multiplier")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_percent >= 100.0:
            raise ValueError("stop_loss_percent must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._vwap = _AnchoredVwap()
        self._adx = _PineAdx(int(config.di_length), int(config.adx_smoothing))
        self._ema = ExponentialMovingAverage(int(config.ema_filter_length))
        self._long_closes: deque[float] = deque(maxlen=int(config.long_entry_limit_lookback))
        self._short_closes: deque[float] = deque(maxlen=int(config.short_entry_limit_lookback))
        self._previous_low: float | None = None
        self._previous_high: float | None = None
        self._previous_close: float | None = None
        self._previous_stop: float | None = None
        self._previous_lower_outer: float | None = None
        self._previous_upper_outer: float | None = None
        self._crossed_lower_outer = False
        self._crossed_upper_outer = False
        self._entry_price = 0.0
        self._run_up = 0.0
        self._exit_armed = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal, lower_outer, upper_outer = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        exit_hit = False
        if not in_position:
            self._reset_position_state()
        elif not self._exit_pending:
            # A position without an entry reference (restart/external) is closed, not held.
            exit_hit = self._entry_price <= 0.0 or self._should_exit(
                bar,
                is_long=is_long,
                lower_outer=lower_outer,
                upper_outer=upper_outer,
            )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            entry = (OrderSide.BUY, min(self._long_closes), close)
        elif short_signal and not is_short:
            entry = (OrderSide.SELL, max(self._short_closes), close)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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
        self._reset_position_state()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool, bool, float, float]:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        source = self._source_value(self.config.vwap_source, open_price, high, low, close)
        ema_source = self._source_value(self.config.ema_filter_source, open_price, high, low, close)
        moment = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        bands = self._vwap.update(source, volume, self._anchor_key(moment))
        self._ema.update_raw(ema_source)
        adx = self._adx.update(high, low, close)
        self._long_closes.append(close)
        self._short_closes.append(close)
        if bands is None:
            lower_outer = upper_outer = source
        else:
            mean, deviation = bands
            lower_outer = mean - deviation * float(self.config.outer_multiplier)
            upper_outer = mean + deviation * float(self.config.outer_multiplier)
        ema = float(self._ema.value) if self._ema.initialized else None
        state = _SignalState(
            low=low,
            high=high,
            close=close,
            lower_outer=lower_outer,
            upper_outer=upper_outer,
            previous_low=self._previous_low,
            previous_high=self._previous_high,
            previous_lower_outer=self._previous_lower_outer,
            previous_upper_outer=self._previous_upper_outer,
            adx=adx,
            ema=ema,
        )
        signals = entry_signals(
            state,
            adx_threshold=float(self.config.adx_threshold),
            ema_filter_enabled=self.config.enable_ema_filter,
        )
        self._crossed_lower_outer = (
            self._previous_low is not None
            and self._previous_lower_outer is not None
            and self._previous_low >= self._previous_lower_outer
            and low < lower_outer
        )
        self._crossed_upper_outer = (
            self._previous_high is not None
            and self._previous_upper_outer is not None
            and self._previous_high <= self._previous_upper_outer
            and high > upper_outer
        )
        self._previous_low = low
        self._previous_high = high
        self._previous_lower_outer = lower_outer
        self._previous_upper_outer = upper_outer
        return signals[0], signals[1], lower_outer, upper_outer

    def _should_exit(self, bar: Bar, *, is_long: bool, lower_outer: float, upper_outer: float) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._run_up = max(self._run_up, high) if is_long else min(self._run_up, low)
        stop = trailing_stop(
            is_long=is_long,
            entry_price=self._entry_price,
            run_up=self._run_up,
            stop_loss_fraction=float(self.config.stop_loss_percent) / 100.0,
            start_trailing_fraction=float(self.config.start_trailing_after_percent) / 100.0,
            trail_fraction=float(self.config.trail_behind_percent) / 100.0,
        )
        crossed_stop = False
        if self._previous_close is not None and self._previous_stop is not None:
            crossed_stop = (
                self._previous_close <= self._previous_stop and close > stop
            ) or (
                self._previous_close >= self._previous_stop and close < stop
            )
        if is_long:
            hit_target = high > self._entry_price * (1.0 + float(self.config.take_profit_percent) / 100.0)
            crossed_outer = self._crossed_upper_outer
        else:
            target = self._entry_price * (1.0 - float(self.config.take_profit_percent) / 100.0)
            hit_target = low > target
            crossed_outer = self._crossed_lower_outer
        self._exit_armed = self._exit_armed or crossed_stop or hit_target or (
            self.config.close_early_if_crosses_outer_band and crossed_outer
        )
        self._previous_close = close
        self._previous_stop = stop
        if not self._exit_armed:
            return False
        target_price = self._entry_price * (
            1.0 + float(self.config.take_profit_percent) / 100.0
            if is_long
            else 1.0 - float(self.config.take_profit_percent) / 100.0
        )
        if is_long:
            return low <= stop or high >= target_price
        return high >= stop or low <= target_price

    def _enter(self, side: OrderSide, limit_price: float, reference_price: float) -> None:
        quantity = self._quantity(reference_price)
        if quantity is None:
            return
        self._entry_price = limit_price
        self._run_up = limit_price
        self._exit_armed = False
        self._previous_close = reference_price
        self._previous_stop = None
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=self.instrument.make_price(limit_price),
                time_in_force=TimeInForce.GTC,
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

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _reset_position_state(self) -> None:
        if not self._has_pending():
            self._entry_price = 0.0
            self._run_up = 0.0
            self._exit_armed = False
            self._previous_stop = None

    def _anchor_key(self, moment: datetime) -> tuple[int, ...]:
        if self.config.anchor_period == "Session":
            return moment.year, moment.month, moment.day
        if self.config.anchor_period == "Week":
            iso = moment.isocalendar()
            return iso.year, iso.week
        if self.config.anchor_period == "Month":
            return moment.year, moment.month
        if self.config.anchor_period == "Quarter":
            return moment.year, (moment.month - 1) // 3 + 1
        return (moment.year,)

    @staticmethod
    def _source_value(name: str, open_price: float, high: float, low: float, close: float) -> float:
        if name == "open":
            return open_price
        if name == "high":
            return high
        if name == "low":
            return low
        if name == "close":
            return close
        if name == "hl2":
            return (high + low) / 2.0
        if name == "hlc3":
            return (high + low + close) / 3.0
        if name == "hlcc4":
            return (high + low + 2.0 * close) / 4.0
        return (open_price + high + low + close) / 4.0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
