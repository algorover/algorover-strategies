from __future__ import annotations

from collections import deque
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
    """Calculate Pine Script's RMA after a full simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the initialized RMA when available."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineDmi:
    """Maintain Pine-compatible positive DI, negative DI, and ADX values."""

    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self.true_range = WilderRma(di_length)
        self.plus_movement = WilderRma(di_length)
        self.minus_movement = WilderRma(di_length)
        self.adx = WilderRma(adx_smoothing)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        """Return ``(plus_di, minus_di, adx)`` after both Wilder windows initialize."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            up = high - self.previous_high  # type: ignore[operator]
            down = self.previous_low - low  # type: ignore[operator]
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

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
        dx = 0.0 if directional_sum == 0.0 else 100.0 * abs(plus_di - minus_di) / directional_sum
        adx = self.adx.update(dx)
        if adx is None:
            return None
        return plus_di, minus_di, adx


class DmiSignalEngine:
    """Translate completed-bar DMI state transitions into long-only actions."""

    def __init__(self, adx_smoothing: int, di_length: int, consolidation_adx: float) -> None:
        self.dmi = PineDmi(di_length, adx_smoothing)
        self.consolidation_adx = consolidation_adx
        self.previous_strong_up = False

    def update(self, high: float, low: float, close: float) -> str | None:
        """Return ``ENTER_LONG``, ``EXIT_LONG``, or no action for one completed bar."""
        values = self.dmi.update(high, low, close)
        if values is None:
            return None
        plus_di, minus_di, adx = values
        strong_up = adx > self.consolidation_adx and plus_di > minus_di
        if strong_up and not self.previous_strong_up:
            action = "ENTER_LONG"
        elif self.previous_strong_up and not strong_up:
            action = "EXIT_LONG"
        else:
            action = None
        self.previous_strong_up = strong_up
        return action


class DirectionalMovementIndexStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 427125."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 7
    consolidation_adx: PositiveFloat = 25.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.1
    max_hold_bars: PositiveInt = 336
    warmup_days: PositiveInt = 2


class DirectionalMovementIndexStrategy(Strategy):
    """Long-only bar migration of the FMZ Directional Movement Index strategy."""

    def __init__(self, config: DirectionalMovementIndexStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 30 * 60:
            raise ValueError("bar_type must use the source thirty-minute timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()

    def _new_signal_engine(self) -> DmiSignalEngine:
        """Build a clean signal engine from the immutable strategy config."""
        return DmiSignalEngine(
            adx_smoothing=self.config.adx_smoothing,
            di_length=self.config.di_length,
            consolidation_adx=self.config.consolidation_adx,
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
        action = self._update_signal(bar)
        flat = self.portfolio.is_flat(self.config.instrument_id)
        self._held_bars = 0 if flat else self._held_bars + 1
        if self._exit_pending or self._held_bars >= self.config.max_hold_bars or action == "EXIT_LONG":
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            if not flat:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not self._has_pending_orders():
                self._exit_pending = False
            return
        if action is None or self._has_pending_orders():
            return
        if flat:
            self._submit_entry(bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Update DMI from one completed source bar and return its transition action."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, close: float) -> None:
        """Submit a long market entry sized to the source percent-of-equity setting."""
        quantity = self._qty(close)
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
                strategy_slug="directional-movement-index", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="directional-movement-index", instrument_id=str(self.config.instrument_id),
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
        self.signals = self._new_signal_engine()
