from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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


class WilderRma:
    """Calculate Pine-compatible Wilder smoothing with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume a value and return the current average, or None during seeding."""
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class DmiBalanceSignalEngine:
    """Reproduce Pine DMI, ADX, and the source crossover conditions."""

    def __init__(self, dmi_length: int, adx_smoothing: int) -> None:
        self._true_range = WilderRma(dmi_length)
        self._plus_movement = WilderRma(dmi_length)
        self._minus_movement = WilderRma(dmi_length)
        self._adx = WilderRma(adx_smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._previous_plus: float | None = None
        self._previous_minus: float | None = None
        self._previous_adx: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Consume a completed bar and return `(buy_signal, sell_signal)`."""
        if (
            self._previous_high is None
            or self._previous_low is None
            or self._previous_close is None
        ):
            self._previous_high = high
            self._previous_low = low
            self._previous_close = close
            return False, False

        upward_move = high - self._previous_high
        downward_move = self._previous_low - low
        plus_movement = upward_move if upward_move > downward_move and upward_move > 0.0 else 0.0
        minus_movement = (
            downward_move if downward_move > upward_move and downward_move > 0.0 else 0.0
        )
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

        smoothed_range = self._true_range.update(true_range)
        smoothed_plus = self._plus_movement.update(plus_movement)
        smoothed_minus = self._minus_movement.update(minus_movement)
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return False, False

        if smoothed_range == 0.0:
            plus = 0.0
            minus = 0.0
        else:
            plus = 100.0 * smoothed_plus / smoothed_range
            minus = 100.0 * smoothed_minus / smoothed_range
        directional_sum = plus + minus
        dx = 0.0 if directional_sum == 0.0 else 100.0 * abs(plus - minus) / directional_sum
        adx = self._adx.update(dx)
        if adx is None:
            return False, False

        if (
            self._previous_plus is None
            or self._previous_minus is None
            or self._previous_adx is None
        ):
            buy_signal, sell_signal = False, False
        else:
            buy_signal, sell_signal = self.crossovers(
                previous_plus=self._previous_plus,
                previous_minus=self._previous_minus,
                previous_adx=self._previous_adx,
                plus=plus,
                minus=minus,
                adx=adx,
            )
        self._previous_plus = plus
        self._previous_minus = minus
        self._previous_adx = adx
        return buy_signal, sell_signal

    @staticmethod
    def crossovers(
        previous_plus: float,
        previous_minus: float,
        previous_adx: float,
        plus: float,
        minus: float,
        adx: float,
    ) -> tuple[bool, bool]:
        """Return `(buy_signal, sell_signal)` from two consecutive DMI states."""
        buy_signal = (
            previous_plus <= previous_minus
            and plus > minus
            and previous_plus <= previous_adx
            and plus > adx
        )
        sell_signal = (
            (previous_plus >= previous_minus and plus < minus)
            or (previous_plus >= previous_adx and plus < adx)
        )
        return buy_signal, sell_signal


class DmiBalanceBuySellStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based migration of FMZ strategy 440853."""

    instrument_id: InstrumentId
    bar_type: BarType
    dmi_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.11
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 42


class DmiBalanceBuySellStrategy(Strategy):
    """Enter long on the dual DMI crossover and exit on either crossunder."""

    def __init__(self, config: DmiBalanceBuySellStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self._exit_pending = False
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source daily timeframe")
        self.instrument: Instrument | None = None
        self.signals = DmiBalanceSignalEngine(
            dmi_length=config.dmi_length,
            adx_smoothing=config.adx_smoothing,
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
        buy_signal, sell_signal = self._update_signal(bar)
        flat = self.portfolio.is_flat(self.config.instrument_id)
        self._held_bars = 0 if flat else self._held_bars + 1
        if self._exit_pending or self._held_bars >= self.config.max_hold_bars or sell_signal:
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            if not flat:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not self._has_pending_orders():
                self._exit_pending = False
            return
        if self._has_pending_orders():
            return
        if buy_signal and flat:
            self._submit_entry(bar.close.as_double())

    def _update_signal(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicator state and return `(buy_signal, sell_signal)`."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, price: float) -> None:
        """Submit a managed capital-fraction long target."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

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
                strategy_slug="dmi-balance-buy-sell-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dmi-balance-buy-sell-strategy", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._exit_pending = False
        self.signals = DmiBalanceSignalEngine(
            dmi_length=self.config.dmi_length,
            adx_smoothing=self.config.adx_smoothing,
        )
