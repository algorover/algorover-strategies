from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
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


PositionSide = Literal[-1, 0, 1]
STRATEGY_SLUG = "dynamic-atr-ema-crossover"


class PineEma:
    """Calculate an EMA with the recursive initialization used by Pine."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
            return
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value

    def reset(self) -> None:
        self.value = None


class PineAtr:
    """Calculate true range followed by Pine-compatible Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._seed_ranges: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed_ranges.append(true_range)
            if len(self._seed_ranges) == self.period:
                self.value = sum(self._seed_ranges) / self.period
            return
        self.value = ((self.period - 1) * self.value + true_range) / self.period

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._seed_ranges.clear()


def crossover_signal(
    *,
    previous_short: float | None,
    previous_long: float | None,
    current_short: float,
    current_long: float,
) -> PositionSide:
    """Return 1 for a bullish cross, -1 for a bearish cross, or 0 otherwise."""
    if previous_short is None or previous_long is None:
        return 0
    if current_short > current_long and previous_short <= previous_long:
        return 1
    if current_short < current_long and previous_short >= previous_long:
        return -1
    return 0


def exit_prices(
    *,
    direction: PositionSide,
    close: float,
    atr: float,
    take_profit_multiplier: float,
    stop_loss_multiplier: float,
) -> tuple[float, float]:
    """Return the take-profit and stop prices anchored to the signal-bar close."""
    if direction == 1:
        return (
            close + atr * take_profit_multiplier,
            close - atr * stop_loss_multiplier,
        )
    if direction == -1:
        return (
            close - atr * take_profit_multiplier,
            close + atr * stop_loss_multiplier,
        )
    raise ValueError("direction must be long or short")


class DynamicAtrEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 477560."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 9
    long_ema_period: PositiveInt = 21
    atr_period: PositiveInt = 14
    take_profit_atr_multiplier: PositiveFloat = 2.0
    stop_loss_atr_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0023
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicAtrEmaCrossoverStrategy(Strategy):
    """Trade confirmed EMA crosses with signal-bar ATR bracket exits.

    The bracket entry is sized by the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the fixed 1-unit quantity);
    its ATR stop-loss and take-profit children are reduce-only. An opposite cross cancels
    the old bracket, closes the position reduce-only and defers the new bracket until the
    account is flat with no open or in-flight orders (checked on position close and on
    order cancel). A position found without any resting bracket child or in-flight order
    is closed through a persistent reduce-only exit latch.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    unprotected-position exit latch.
    """

    def __init__(self, config: DynamicAtrEmaCrossoverConfig) -> None:
        super().__init__(config)
        if config.short_ema_period >= config.long_ema_period:
            raise ValueError("short_ema_period must be less than long_ema_period")
        if config.stop_loss_atr_multiplier < 0.1:
            raise ValueError("stop_loss_atr_multiplier must be at least 0.1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.short_ema = PineEma(config.short_ema_period)
        self.long_ema = PineEma(config.long_ema_period)
        self.atr = PineAtr(config.atr_period)
        self._exit_pending = False
        self._deferred_entry: tuple[PositionSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        previous_short = self.short_ema.value
        previous_long = self.long_ema.value
        self.short_ema.update(close)
        self.long_ema.update(close)
        self.atr.update(bar.high.as_double(), bar.low.as_double(), close)
        assert self.short_ema.value is not None
        assert self.long_ema.value is not None
        signal = crossover_signal(
            previous_short=previous_short,
            previous_long=previous_long,
            current_short=self.short_ema.value,
            current_long=self.long_ema.value,
        )
        if not allow_orders:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        current_side = self._current_side()
        unprotected = current_side != 0 and not self._has_any_orders()
        if self._exit_pending or unprotected:
            if self._latch_exit(current_side != 0):
                return
            current_side = 0
        if signal == 0 or self.atr.value is None or current_side == signal:
            return
        if current_side != 0:
            # Replace the prior bracket: close first, open only once actually flat.
            self._deferred_entry = (signal, close, self.atr.value)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        # Flat: any leftover resting orders are reduce-only bracket children.
        self.cancel_all_orders(self.config.instrument_id)
        self._submit_bracket(signal, close, self.atr.value)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        if self._deferred_entry is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_any_orders():
            return
        direction, close, atr = self._deferred_entry
        self._deferred_entry = None
        self._submit_bracket(direction, close, atr)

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
        if self._has_any_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_any_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_bracket(self, direction: PositionSide, close: float, atr: float) -> None:
        """Submit a managed-size entry with fixed reduce-only ATR exits."""
        assert self.instrument is not None
        take_profit, stop_loss = exit_prices(
            direction=direction,
            close=close,
            atr=atr,
            take_profit_multiplier=float(self.config.take_profit_atr_multiplier),
            stop_loss_multiplier=float(self.config.stop_loss_atr_multiplier),
        )
        if stop_loss <= 0.0 or take_profit <= 0.0:
            return
        try:
            take_profit_price = self.instrument.make_price(take_profit)
            stop_loss_price = self.instrument.make_price(stop_loss)
        except ValueError:
            self.log.warning("Exit prices violate instrument precision")
            return
        quantity = self._qty(close)
        if quantity is None:
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL,
            quantity=quantity,
            sl_trigger_price=stop_loss_price,
            tp_price=take_profit_price,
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
        self.short_ema.reset()
        self.long_ema.reset()
        self.atr.reset()
        self._exit_pending = False
        self._deferred_entry = None
