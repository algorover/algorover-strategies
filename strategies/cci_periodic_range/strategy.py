from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta
from statistics import fmean

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def commodity_channel_index(typical_prices: tuple[float, ...] | list[float]) -> float:
    """Return TA-Lib-compatible CCI for one complete typical-price window."""

    average = fmean(typical_prices)
    mean_deviation = fmean(abs(value - average) for value in typical_prices)
    if mean_deviation <= 1e-12:
        return 0.0
    return (typical_prices[-1] - average) / (0.015 * mean_deviation)


def crossing_action(
    position: int,
    older_average: float,
    newer_average: float,
    diff: float,
) -> str | None:
    """Map the source's strict CCI-average crossings to one lifecycle action."""

    if position == 0 and older_average < diff and newer_average > diff:
        return "enter_long"
    if position == 0 and older_average > -diff and newer_average < -diff:
        return "enter_short"
    if position > 0 and older_average > diff and newer_average < diff:
        return "exit_long"
    if position < 0 and older_average < -diff and newer_average > -diff:
        return "exit_short"
    return None


class CciPeriodicRangeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 60287."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    diff: PositiveFloat = 40.0
    cci_length: PositiveInt = 100
    average_length: PositiveInt = 10
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5


class CciPeriodicRange(Strategy):
    """Trade strict crossings of a completed-bar CCI moving average.

    The source calculates CCI from high, low, and close, then compares two
    consecutive averages that both end before the current bar. Crossings above
    the positive threshold open or close longs, while crossings below the
    negative threshold open or close shorts. Exit signals flatten the existing
    side and never reverse it in the same callback.
    """

    def __init__(self, config: CciPeriodicRangeConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._typical_prices: deque[float] = deque(maxlen=config.cci_length)
        self._cci_values: deque[float] = deque(maxlen=config.average_length + 2)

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        averages = self._update_indicators(bar)
        if averages is None or self._has_pending():
            return

        older_average, newer_average = averages
        position = self._position_direction()
        action = crossing_action(position, older_average, newer_average, self.config.diff)
        if action in {"exit_long", "exit_short"}:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "enter_long":
            self._submit_market(OrderSide.BUY)
        elif action == "enter_short":
            self._submit_market(OrderSide.SELL)

    def _update_indicators(self, bar: Bar) -> tuple[float, float] | None:
        """Advance CCI and return the two source-aligned completed-bar averages."""

        typical_price = (
            bar.high.as_double() + bar.low.as_double() + bar.close.as_double()
        ) / 3.0
        self._typical_prices.append(typical_price)
        if len(self._typical_prices) < self.config.cci_length:
            return None
        self._cci_values.append(commodity_channel_index(tuple(self._typical_prices)))
        required = self.config.average_length + 2
        if len(self._cci_values) < required:
            return None

        values = tuple(self._cci_values)
        older = fmean(values[: self.config.average_length])
        newer = fmean(values[1 : self.config.average_length + 1])
        return older, newer

    def _position_direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_market(self, side: OrderSide) -> None:
        assert self.instrument is not None
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _managed_quantity(self, price: float):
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
                strategy_slug="cci-periodic-range", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-periodic-range", instrument_id=str(self.config.instrument_id),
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
        self._typical_prices.clear()
        self._cci_values.clear()

        return True
