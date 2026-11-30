from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean

from nautilus_trader.config import PositiveFloat
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def cci(values: tuple[float, ...] | list[float]) -> float | None:
    """Return Pine-compatible CCI for one complete source window."""

    if not values:
        return None
    average = fmean(values)
    mean_deviation = fmean(abs(value - average) for value in values)
    if mean_deviation <= 1e-12:
        return 0.0
    return (values[-1] - average) / (0.015 * mean_deviation)


def entry_signal(
    previous_cci: float | None,
    current_cci: float,
    lower_band: float,
    open_price: float,
    close_price: float,
    strength_pct: float,
) -> bool:
    """Return whether the source long-entry conditions hold on this bar."""

    strength_level = open_price * (1.0 + strength_pct / 100.0)
    return (
        previous_cci is not None
        and previous_cci < lower_band
        and current_cci > previous_cci
        and close_price > strength_level
    )


def exit_signal(
    current_cci: float,
    upper_band: float,
    close_price: float,
    entry_price: float,
    stop_loss_pct: float,
) -> bool:
    """Return whether the source target or strict close-based stop is active."""

    stop_price = entry_price * (1.0 - stop_loss_pct / 100.0)
    return current_cci > upper_band or (entry_price > 0.0 and close_price < stop_price)


class CciStrongBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 432225."""

    instrument_id: InstrumentId
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    bar_type: BarType
    cci_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 8.0
    strength_pct: float = 0.25
    upper_band: float = 150.0
    lower_band: float = -150.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 20


class CciStrongBreakthrough(Strategy):
    """Long-only daily CCI recovery strategy migrated from FMZ 432225.

    CCI uses close prices and Pine's mean absolute deviation formula. A long
    entry requires the prior CCI to remain below the lower band, the current
    CCI to rise, and the signal bar to close above its configured strength
    threshold. An open long exits when CCI exceeds the upper band or the bar
    close falls strictly below the fixed percentage stop based on average entry.
    """

    def __init__(self, config: CciStrongBreakthroughConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.strength_pct < 0.0:
            raise ValueError("strength_pct must be >= 0")
        if config.lower_band > 0.0:
            raise ValueError("lower_band must be <= 0")
        if config.upper_band < 0.0:
            raise ValueError("upper_band must be >= 0")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.cci_length)
        self._previous_cci: float | None = None
        self._entry_price = 0.0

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
            value = self._update_cci(data)
            if value is not None:
                # Preserve the final warm-up value for the first live comparison.
                self._previous_cci = value

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        current_cci = self._update_cci(bar)
        if current_cci is None:
            return

        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        should_enter = entry_signal(
            self._previous_cci,
            current_cci,
            self.config.lower_band,
            open_price,
            close_price,
            self.config.strength_pct,
        )
        self._previous_cci = current_cci
        # Indicators advance while orders are pending to prevent stale signals.
        if self._has_pending():
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            if exit_signal(
                current_cci,
                self.config.upper_band,
                close_price,
                self._average_entry() or self._entry_price,
                self.config.stop_loss_pct,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
            return
        if should_enter:
            self._enter(close_price)

    def _update_cci(self, bar: Bar) -> float | None:
        """Append one close and return CCI, or ``None`` during warm-up."""

        self._closes.append(bar.close.as_double())
        if len(self._closes) < self.config.cci_length:
            return None
        return cci(tuple(self._closes))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _enter(self, close_price: float) -> None:
        assert self.instrument is not None
        quantity = self._managed_quantity(close_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_price = close_price

    def _managed_quantity(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="cci-strong-breakthrough", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-strong-breakthrough", instrument_id=str(self.config.instrument_id),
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
        self._closes.clear()
        self._previous_cci = None
        self._entry_price = 0.0
