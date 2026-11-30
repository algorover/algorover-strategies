from __future__ import annotations

from collections import deque
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class SimpleMovingAverage:
    """Calculate the source simple moving average from confirmed closes."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._values: deque[float] = deque(maxlen=period)

    def update(self, close: float) -> None:
        self._values.append(close)
        self.value = sum(self._values) / self.period if len(self._values) == self.period else None

    def reset(self) -> None:
        self.value = None
        self._values.clear()


def crossed_above(
    *,
    previous_close: float,
    close: float,
    previous_basis: float,
    basis: float,
) -> bool:
    """Return Pine-compatible crossover state for close and the middle band."""
    return close > basis and previous_close <= previous_basis


def crossed_below(
    *,
    previous_close: float,
    close: float,
    previous_basis: float,
    basis: float,
) -> bool:
    """Return Pine-compatible crossunder state for close and the middle band."""
    return close < basis and previous_close >= previous_basis


def should_close_long(
    *,
    crossed_middle_down: bool,
    close: float,
    average_entry_price: float,
    stop_loss_pct: float,
    entry_date: date | None,
    bar_date: date,
) -> bool:
    """Return whether the dynamic support or emergency stop closes the long."""
    emergency_stop = close < average_entry_price * (1.0 - stop_loss_pct)
    different_day = entry_date is None or entry_date != bar_date
    return emergency_stop or (crossed_middle_down and different_day)


class BollingerMeanReversionConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 458268."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_period: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 0.02
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1


class BollingerMeanReversionStrategy(Strategy):
    """Trade daily middle-band crossovers with a long-only stop lifecycle."""

    def __init__(self, config: BollingerMeanReversionConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.basis = SimpleMovingAverage(config.bb_period)
        self._previous_close: float | None = None
        self._previous_basis: float | None = None
        self._entry_date: date | None = None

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
        self.basis.update(close)
        current_basis = self.basis.value
        if current_basis is None:
            self._previous_close = close
            return

        cross_up = False
        cross_down = False
        if self._previous_close is not None and self._previous_basis is not None:
            cross_up = crossed_above(
                previous_close=self._previous_close,
                close=close,
                previous_basis=self._previous_basis,
                basis=current_basis,
            )
            cross_down = crossed_below(
                previous_close=self._previous_close,
                close=close,
                previous_basis=self._previous_basis,
                basis=current_basis,
            )

        if allow_orders:
            bar_date = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
            average_entry_price = self._average_entry_price()
            if average_entry_price is not None and should_close_long(
                crossed_middle_down=cross_down,
                close=close,
                average_entry_price=average_entry_price,
                stop_loss_pct=float(self.config.stop_loss_pct),
                entry_date=self._entry_date,
                bar_date=bar_date,
            ):
                self._submit_close()
                self._entry_date = None
            elif cross_up:
                self._entry_date = bar_date
                if average_entry_price is None:
                    self._submit_entry()

        self._previous_close = close
        self._previous_basis = current_basis

    def _open_long_positions(self) -> list:
        """Return this strategy's open long positions for the configured instrument."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return [position for position in positions if position.is_long]

    def _average_entry_price(self) -> float | None:
        """Return the quantity-weighted open price, or None when flat."""
        positions = self._open_long_positions()
        total_quantity = sum(position.quantity.as_double() for position in positions)
        if total_quantity == 0.0:
            return None
        return sum(
            position.avg_px_open * position.quantity.as_double() for position in positions
        ) / total_quantity

    def _submit_entry(self) -> None:
        """Submit the source long market entry using managed notional sizing."""
        assert self.instrument is not None
        close = self._previous_close or 0.0
        quantity = self._position_quantity(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(self.config.quantity),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw:self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-mean-reversion-dynamic-support", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-bands-mean-reversion-dynamic-support", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                     "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                     "actual_notional":minimums.actual_notional})
        return quantity

    def _submit_close(self) -> None:
        """Close the complete long quantity owned by this strategy."""
        assert self.instrument is not None
        raw_quantity = sum(
            position.quantity.as_double() for position in self._open_long_positions()
        )
        if raw_quantity == 0.0:
            return
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Close quantity violates instrument precision")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.basis.reset()
        self._previous_close = None
        self._previous_basis = None
        self._entry_date = None
