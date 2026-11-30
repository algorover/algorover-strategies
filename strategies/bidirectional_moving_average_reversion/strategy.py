from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class MovingAverageLevels:
    """Return structure for the three averages and two shifted entry levels."""

    long_average: float
    short_average: float
    closing_average: float
    long_entry: float
    short_entry: float


def simple_average(values: list[float], period: int) -> float | None:
    """Return the simple average of the latest period, or None while warming up."""
    if period <= 0 or len(values) < period:
        return None
    return sum(values[-period:]) / period


def moving_average_levels(
    values: list[float],
    *,
    long_period: int,
    short_period: int,
    closing_period: int,
    long_shift: float,
    short_shift: float,
    closing_multiplier: float,
) -> MovingAverageLevels | None:
    """Return the source SMA levels after all three series are initialized."""
    long_average = simple_average(values, long_period)
    short_average = simple_average(values, short_period)
    closing_average = simple_average(values, closing_period)
    if long_average is None or short_average is None or closing_average is None:
        return None
    return MovingAverageLevels(
        long_average=long_average,
        short_average=short_average,
        closing_average=closing_average * closing_multiplier,
        long_entry=long_average * long_shift,
        short_entry=short_average * short_shift,
    )


def equity_position_quantity(*, equity: float, lot_percent: float, close: float) -> float:
    """Return base quantity matching the source percent-of-equity lot formula."""
    if equity <= 0.0 or lot_percent <= 0.0 or close <= 0.0:
        return 0.0
    return equity * lot_percent / 100.0 / close


class BidirectionalMovingAverageReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the representable defaults of FMZ strategy 438778."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_ma_period: PositiveInt = 3
    short_ma_period: PositiveInt = 3
    closing_ma_period: PositiveInt = 3
    long_shift: PositiveFloat = 0.96
    short_shift: PositiveFloat = 1.04
    closing_multiplier: PositiveFloat = 1.0
    long_lot_percent: PositiveFloat = 10.0
    short_lot_percent: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.2
    warmup_days: PositiveInt = 1


class BidirectionalMovingAverageReversion(Strategy):
    """Trade both sides with shifted SMA entries and an SMA reversion exit."""

    def __init__(self, config: BidirectionalMovingAverageReversionConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ohlc4_values: list[float] = []

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._append_source(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._append_source(bar)
        levels = moving_average_levels(
            self._ohlc4_values,
            long_period=int(self.config.long_ma_period),
            short_period=int(self.config.short_ma_period),
            closing_period=int(self.config.closing_ma_period),
            long_shift=float(self.config.long_shift),
            short_shift=float(self.config.short_shift),
            closing_multiplier=float(self.config.closing_multiplier),
        )
        if levels is None:
            return

        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        position = positions[0] if positions else None
        if position is None:
            long_quantity = self._entry_quantity(
                price=levels.long_entry,
                lot_percent=float(self.config.long_lot_percent),
            )
            short_quantity = self._entry_quantity(
                price=levels.short_entry,
                lot_percent=float(self.config.short_lot_percent),
            )
            self.cancel_all_orders(self.config.instrument_id)
            self._submit_limit(OrderSide.BUY, long_quantity, levels.long_entry)
            self._submit_limit(OrderSide.SELL, short_quantity, levels.short_entry)
            return

        # Keep only the matching reduce-only mean-reversion exit while exposed.
        # Opposite-side entry limits are reconsidered after the account is flat.
        self.cancel_all_orders(self.config.instrument_id)
        position_quantity = position.quantity.as_double()
        exit_side = OrderSide.SELL if position.is_long else OrderSide.BUY
        self._submit_limit(exit_side, position_quantity, levels.closing_average, reduce_only=True)

    def _append_source(self, bar: Bar) -> None:
        """Append Pine's ohlc4 source and retain only the longest required window."""
        source = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self._ohlc4_values.append(source)
        maximum = max(
            int(self.config.long_ma_period),
            int(self.config.short_ma_period),
            int(self.config.closing_ma_period),
        )
        if len(self._ohlc4_values) > maximum:
            del self._ohlc4_values[:-maximum]

    def _entry_quantity(self, *, price: float, lot_percent: float):
        """Return an instrument-rounded source quantity, or None if invalid."""
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            effective_fraction = float(self.config.order_fraction) * lot_percent / 10.0
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=effective_fraction,
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bidirectional-moving-average-reversion",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bidirectional-moving-average-reversion",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def _submit_limit(
        self,
        side: OrderSide,
        quantity,
        price: float,
        *,
        reduce_only: bool = False,
    ) -> None:
        """Submit one GTC limit order after instrument precision normalization."""
        if quantity is None or price <= 0.0:
            return
        assert self.instrument is not None
        if isinstance(quantity, float):
            if quantity <= 0.0:
                return
            try:
                quantity = self.instrument.make_qty(quantity, round_down=True)
            except ValueError:
                return
        try:
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=self.instrument.make_price(price),
                reduce_only=reduce_only,
            )
        except ValueError:
            return
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ohlc4_values.clear()
