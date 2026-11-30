from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum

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


class BodySignal(Enum):
    """Represent the source signal emitted by a completed bar."""

    PUMP = "pump"
    DUMP = "dump"


class RollingBodyAverage:
    """Maintain the exact simple moving average used by the Pine source."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        if not self.initialized:
            raise RuntimeError("The body average is not initialized")
        return self.total / self.period

    def update(self, body: float) -> None:
        """Append one completed-bar body and evict the oldest excess value."""
        self.values.append(body)
        self.total += body
        if len(self.values) > self.period:
            self.total -= self.values.popleft()

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


def body_signal(
    open_price: float,
    close_price: float,
    average_body: float,
    multiplier: float,
) -> BodySignal | None:
    """Return the literal pump or dump signal for one completed source bar."""
    body = abs(close_price - open_price)
    if body <= average_body * multiplier:
        return None
    if close_price > open_price:
        return BodySignal.PUMP
    if close_price < open_price:
        return BodySignal.DUMP
    return None


def entry_stops(low: float, close: float, stop_loss_pct: float) -> tuple[float, float]:
    """Return the fixed breakout and percentage stops captured at entry signal."""
    return low, close - (close / 100.0 * stop_loss_pct)


def exit_required(
    signal: BodySignal | None,
    low: float,
    breakout_stop: float,
    percentage_stop: float,
) -> bool:
    """Apply Pine's strict dump and low-breach exit conditions."""
    return (
        signal is BodySignal.DUMP
        or low < breakout_stop
        or low < percentage_stop
    )


class CryptocurrencyMomentumBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the cryptocurrency momentum breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    multiplier: PositiveFloat = 3.0
    length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 100.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.11
    warmup_days: PositiveInt = 200


class CryptocurrencyMomentumBreakout(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 430280."""

    def __init__(self, config: CryptocurrencyMomentumBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds the exposure envelope")
        if not 0.1 <= config.stop_loss_pct <= 100:
            raise ValueError("stop_loss_pct must be between 0.1 and 100")
        self.instrument: Instrument | None = None
        self.body_average = RollingBodyAverage(config.length)
        self.breakout_stop = 0.0
        self.percentage_stop = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.body_average.update(
                abs(data.close.as_double() - data.open.as_double()),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        low = bar.low.as_double()
        body = abs(close_price - open_price)
        self.body_average.update(body)
        if not self.body_average.initialized:
            return

        signal = body_signal(
            open_price,
            close_price,
            self.body_average.value,
            self.config.multiplier,
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if signal is BodySignal.PUMP and not is_long and not self._has_pending_orders():
            self.breakout_stop, self.percentage_stop = entry_stops(
                low,
                close_price,
                self.config.stop_loss_pct,
            )
            self._enter_long(close_price)

        if is_long and exit_required(
            signal,
            low,
            self.breakout_stop,
            self.percentage_stop,
        ):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        """Submit one managed target, with current gross and reservations included."""
        if self._has_pending_orders():
            return
        quantity = self._qty(price)
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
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
                strategy_slug="cryptocurrency-momentum-breakout-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cryptocurrency-momentum-breakout-strategy", instrument_id=str(self.config.instrument_id),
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
        self.body_average.reset()
        self.breakout_stop = 0.0
        self.percentage_stop = 0.0
