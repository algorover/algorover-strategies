from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)

STRATEGY_SLUG = "five-day-ema-trend-following"


class FiveDayEmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 5
    enable_extra_stop: bool = False
    stop_distance_ticks: PositiveInt = 5
    risk_reward_ratio: PositiveInt = 3
    show_sell_signals: bool = True
    show_buy_signals: bool = True
    use_extra_condition: bool = False
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0006115
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0007338


@dataclass(frozen=True)
class SignalLevels:
    """Entry, stop, and target levels produced from two completed bars."""

    long_signal: bool
    short_signal: bool
    long_entry: float | None = None
    long_stop: float | None = None
    long_target: float | None = None
    short_entry: float | None = None
    short_stop: float | None = None
    short_target: float | None = None


def calculate_signal_levels(
    *,
    previous_high: float,
    previous_low: float,
    previous_close: float,
    previous_ema: float,
    current_high: float,
    current_low: float,
    current_close: float,
    tick_size: float,
    enable_extra_stop: bool,
    stop_distance_ticks: int,
    risk_reward_ratio: int,
    show_buy_signals: bool,
    show_sell_signals: bool,
    use_extra_condition: bool,
) -> SignalLevels:
    """Return the exact FMZ signal levels without order-system dependencies."""

    long_signal = show_buy_signals and previous_high < previous_ema and previous_high < current_high
    if use_extra_condition:
        long_signal = long_signal and current_close > previous_close

    short_signal = show_sell_signals and previous_low > previous_ema and previous_low > current_low
    if use_extra_condition:
        short_signal = short_signal and current_close < previous_close

    long_entry = previous_high if long_signal else None
    long_stop = None
    long_target = None
    if long_entry is not None:
        long_stop = (
            previous_low - stop_distance_ticks * tick_size
            if enable_extra_stop
            else previous_low
        )
        risk = long_entry - long_stop if enable_extra_stop else previous_high - previous_low
        long_target = long_entry + risk * risk_reward_ratio

    short_entry = previous_low if short_signal else None
    short_stop = None
    short_target = None
    if short_entry is not None:
        short_stop = (
            previous_high + stop_distance_ticks * tick_size
            if enable_extra_stop
            else previous_high
        )
        risk = short_stop - short_entry if enable_extra_stop else previous_high - previous_low
        short_target = short_entry - risk * risk_reward_ratio

    return SignalLevels(
        long_signal=long_signal,
        short_signal=short_signal,
        long_entry=long_entry,
        long_stop=long_stop,
        long_target=long_target,
        short_entry=short_entry,
        short_stop=short_stop,
        short_target=short_target,
    )


class FiveDayEmaTrendFollowing(Strategy):
    """Long-only EMA breakout strategy migrated from FMZ strategy 477512.

    A long signal occurs when the previous high is below the previous EMA and
    the current bar breaks that high. The mirrored short setup is tracked only
    for lifecycle parity with the source and never submits a short order.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed ``trade_size`` maps to
    ``order_fraction``). The source prior-low stop and risk-reward target cancel open
    orders and close reduce-only through a persistent latch until the account is flat
    with nothing pending. A long position without a recorded stop (restart) has no
    reconstructable signal-bar stop and is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    unprotected-position close.
    """

    def __init__(self, config: FiveDayEmaTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._long_triggered = False
        self._long_stop: float | None = None
        self._long_target: float | None = None
        self._short_triggered = False
        self._short_stop: float | None = None
        self._short_target: float | None = None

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
        action = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exit_long = action is not None and action[1]
        # A long without a recorded stop (restart) cannot rebuild the signal-bar stop.
        unprotected = is_long and not self._long_triggered
        if self._exit_pending or (is_long and exit_long) or unprotected:
            self._long_triggered = False
            if self._latch_exit(is_long):
                return
            is_long = False
        if action is None or self._has_pending():
            return
        enter_long, _ = action
        if enter_long and not is_long:
            self._enter_long(bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_ema = float(self._ema.value) if self._ema.initialized else None

        levels = None
        if (
            previous_ema is not None
            and self._previous_high is not None
            and self._previous_low is not None
            and self._previous_close is not None
            and self.instrument is not None
        ):
            levels = calculate_signal_levels(
                previous_high=self._previous_high,
                previous_low=self._previous_low,
                previous_close=self._previous_close,
                previous_ema=previous_ema,
                current_high=high,
                current_low=low,
                current_close=close,
                tick_size=self.instrument.price_increment.as_double(),
                enable_extra_stop=self.config.enable_extra_stop,
                stop_distance_ticks=int(self.config.stop_distance_ticks),
                risk_reward_ratio=int(self.config.risk_reward_ratio),
                show_buy_signals=self.config.show_buy_signals,
                show_sell_signals=self.config.show_sell_signals,
                use_extra_condition=self.config.use_extra_condition,
            )

        self._ema.update_raw(close)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        if not trade or levels is None:
            return None

        enter_long = False
        if levels.long_signal and not self._long_triggered:
            self._long_triggered = True
            self._long_stop = levels.long_stop
            self._long_target = levels.long_target
            enter_long = True

        if levels.short_signal and not self._short_triggered:
            self._short_triggered = True
            self._short_stop = levels.short_stop
            self._short_target = levels.short_target

        exit_long = False
        if self._long_triggered:
            if self._long_stop is not None and low <= self._long_stop:
                self._long_triggered = False
                exit_long = True
            if self._long_target is not None and high >= self._long_target:
                self._long_triggered = False
                exit_long = True

        if self._short_triggered:
            if self._short_stop is not None and high >= self._short_stop:
                self._short_triggered = False
            if self._short_target is not None and low <= self._short_target:
                self._short_triggered = False

        return enter_long and not exit_long, exit_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._long_triggered = False
        self._long_stop = None
        self._long_target = None
        self._short_triggered = False
        self._short_stop = None
        self._short_target = None
        self._exit_pending = False
