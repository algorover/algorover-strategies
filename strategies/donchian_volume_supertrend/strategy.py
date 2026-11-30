from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Supertrend:
    """Calculate Pine-style SuperTrend values from completed OHLC bars."""

    def __init__(self, multiplier: float, length: int) -> None:
        self.multiplier = multiplier
        self.length = length
        self._true_ranges: deque[float] = deque(maxlen=length)
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._upper_band: float | None = None
        self._lower_band: float | None = None
        self._value: float | None = None
        self._direction = 1

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the current SuperTrend value, or None during ATR warm-up."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )

        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.length:
                self._atr = sum(self._true_ranges) / self.length
        else:
            self._atr = (
                self._atr * (self.length - 1) + true_range
            ) / self.length

        if self._atr is None:
            self._previous_close = close
            return None

        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self.multiplier * self._atr
        basic_lower = midpoint - self.multiplier * self._atr
        previous_upper = self._upper_band
        previous_lower = self._lower_band
        previous_value = self._value

        if previous_upper is None or self._previous_close is None:
            upper = basic_upper
        elif basic_upper < previous_upper or self._previous_close > previous_upper:
            upper = basic_upper
        else:
            upper = previous_upper

        if previous_lower is None or self._previous_close is None:
            lower = basic_lower
        elif basic_lower > previous_lower or self._previous_close < previous_lower:
            lower = basic_lower
        else:
            lower = previous_lower

        if previous_value is None or previous_upper is None:
            direction = 1
        elif previous_value == previous_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1

        self._upper_band = upper
        self._lower_band = lower
        self._direction = direction
        self._value = upper if direction == 1 else lower
        self._previous_close = close
        return self._value

    def reset(self) -> None:
        self._true_ranges.clear()
        self._atr = None
        self._previous_close = None
        self._upper_band = None
        self._lower_band = None
        self._value = None
        self._direction = 1


class _DonchianVolumeSignal:
    """Reproduce the source breakout, volume filter, and crossing exits."""

    def __init__(
        self,
        donchian_length: int,
        average_volume_length: int,
        use_volume_filter: bool,
        supertrend_multiplier: float,
        supertrend_length: int,
        exit_option: int,
    ) -> None:
        self.donchian_length = donchian_length
        self.average_volume_length = average_volume_length
        self.use_volume_filter = use_volume_filter
        self.exit_option = exit_option
        self._highs: deque[float] = deque(maxlen=donchian_length)
        self._lows: deque[float] = deque(maxlen=donchian_length)
        self._volumes: deque[float] = deque(maxlen=average_volume_length)
        self._supertrend = _Supertrend(supertrend_multiplier, supertrend_length)
        self._previous_close: float | None = None
        self._previous_prior_upper: float | None = None
        self._previous_prior_lower: float | None = None
        self._previous_prior_basis: float | None = None
        self._previous_supertrend: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[bool, bool]:
        """Return the long-entry flag and selected close-position flag."""
        prior_upper = max(self._highs) if len(self._highs) == self.donchian_length else None
        prior_lower = min(self._lows) if len(self._lows) == self.donchian_length else None
        prior_basis = (
            (prior_upper + prior_lower) / 2.0
            if prior_upper is not None and prior_lower is not None
            else None
        )

        self._volumes.append(volume)
        average_volume = (
            sum(self._volumes) / self.average_volume_length
            if len(self._volumes) == self.average_volume_length
            else None
        )
        volume_passes = not self.use_volume_filter or (
            average_volume is not None and volume > average_volume
        )
        entry = (
            prior_upper is not None
            and self._previous_close is not None
            and self._previous_prior_upper is not None
            and close > prior_upper
            and self._previous_close <= self._previous_prior_upper
            and volume_passes
        )

        supertrend = self._supertrend.update(high, low, close)
        exit_signal = False
        if self.exit_option == 1:
            exit_signal = self._crossed_below(close, prior_lower, self._previous_prior_lower)
        elif self.exit_option == 2:
            exit_signal = self._crossed_below(close, prior_basis, self._previous_prior_basis)
        elif self.exit_option == 3:
            exit_signal = self._crossed_below(close, supertrend, self._previous_supertrend)

        self._highs.append(high)
        self._lows.append(low)
        self._previous_close = close
        self._previous_prior_upper = prior_upper
        self._previous_prior_lower = prior_lower
        self._previous_prior_basis = prior_basis
        self._previous_supertrend = supertrend
        return entry, exit_signal

    def _crossed_below(
        self,
        close: float,
        boundary: float | None,
        previous_boundary: float | None,
    ) -> bool:
        return (
            boundary is not None
            and previous_boundary is not None
            and self._previous_close is not None
            and close < boundary
            and self._previous_close >= previous_boundary
        )

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._supertrend.reset()
        self._previous_close = None
        self._previous_prior_upper = None
        self._previous_prior_lower = None
        self._previous_prior_basis = None
        self._previous_supertrend = None


STRATEGY_SLUG = "donchian-volume-supertrend"


def _long_stop_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; unknown entry fails closed."""
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


class DonchianVolumeSupertrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    average_volume_length: PositiveInt = 20
    use_volume_filter: bool = True
    supertrend_multiplier: PositiveFloat = 2.0
    supertrend_length: PositiveInt = 10
    donchian_length: PositiveInt = 21
    exit_option: PositiveInt = 3
    trailing_loss_pct: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.02
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class DonchianVolumeSupertrend(Strategy):
    """Trade long Donchian breakouts and preserve the selected source exit.

    Managed runtime: one long position sized by the shared capital-fraction decision
    against the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in
    the source) and every source exit cancel open orders and close reduce-only through
    a latch that holds until the position is actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DonchianVolumeSupertrendConfig) -> None:
        super().__init__(config)
        if config.exit_option not in (1, 2, 3, 4):
            raise ValueError("exit_option must be between 1 and 4")
        if config.trailing_loss_pct > 100.0:
            raise ValueError("trailing_loss_pct must be <= 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _DonchianVolumeSignal(
            donchian_length=config.donchian_length,
            average_volume_length=config.average_volume_length,
            use_volume_filter=config.use_volume_filter,
            supertrend_multiplier=config.supertrend_multiplier,
            supertrend_length=config.supertrend_length,
            exit_option=config.exit_option,
        )
        self._trailing_stop: float | None = None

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
        entry_signal, exit_signal = self._update_signals(bar)
        is_long = not self.portfolio.is_flat(self.config.instrument_id)
        stop_hit = is_long and self._stop_required(bar)
        if self._exit_pending or stop_hit:
            self._trailing_stop = None
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending_orders():
            return

        if is_long and self.config.exit_option == 4:
            active_stop = self._trailing_stop
            if active_stop is not None and bar.low.as_double() <= active_stop:
                self._close_long()
                return
            candidate = bar.close.as_double() * (1.0 - self.config.trailing_loss_pct / 100.0)
            self._trailing_stop = max(active_stop or candidate, candidate)
        elif not is_long:
            self._trailing_stop = None

        if is_long and exit_signal:
            self._close_long()
        elif not is_long and entry_signal:
            self._enter_long(bar.close.as_double())

    def _update_signals(self, bar: Bar) -> tuple[bool, bool]:
        """Return entry and exit flags after consuming one completed bar."""
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _close_long(self) -> None:
        self._trailing_stop = None
        self._latch_exit(True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_long:
            # Unknown or non-long exposure in a long-only strategy: exit rather than hold.
            return True
        return _long_stop_hit(
            float(positions[0].avg_px_open), bar.low.as_double(), float(self.config.stop_loss_pct),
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signals.reset()
        self._trailing_stop = None
