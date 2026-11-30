from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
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


class BollingerBandsMomentumBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration matching the numeric defaults of FMZ strategy 435903."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 1.5
    trade_size: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 2


class BollingerBandsMomentumBreakoutStrategy(Strategy):
    """Reverse on close/SMA crossings using one-hour external bars.

    The source places each band-based close call inside the corresponding
    basis-crossing entry branch. With a nonnegative band width, those close
    conditions cannot trigger on that same bar, so entries only reverse when
    price crosses the middle band in the opposite direction.
    """

    def __init__(self, config: BollingerBandsMomentumBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._previous_close: float | None = None
        self._previous_basis: float | None = None
        self._bars_in_position = 0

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        direction = self._update_state(bar)
        if direction is None:
            return
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            return
        if self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                close = bar.close.as_double()
                stopped = (is_long and close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)) or (
                    is_short and close >= entry * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
        else:
            self._bars_in_position = 0
        if direction == OrderSide.BUY:
            if is_long:
                return
            self._submit_entry(direction, reversing=is_short)
        else:
            if is_short:
                return
            self._submit_entry(direction, reversing=is_long)

    def _update_state(self, bar: Bar) -> OrderSide | None:
        """Update the indicator and return BUY, SELL, or None for this bar."""

        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        basis = self.bollinger.middle
        direction = self._cross_direction(
            previous_close=self._previous_close,
            previous_basis=self._previous_basis,
            close=close,
            basis=basis,
            initialized=self.bollinger.initialized,
        )
        self._previous_close = close
        self._previous_basis = basis
        return direction

    @staticmethod
    def _cross_direction(
        *,
        previous_close: float | None,
        previous_basis: float | None,
        close: float,
        basis: float,
        initialized: bool,
    ) -> OrderSide | None:
        """Return the PineScript crossover direction for two adjacent bars."""

        if not initialized or previous_close is None or previous_basis is None:
            return None
        if close > basis and previous_close <= previous_basis:
            return OrderSide.BUY
        if close < basis and previous_close >= previous_basis:
            return OrderSide.SELL
        return None

    def _submit_entry(self, side: OrderSide, *, reversing: bool) -> None:
        """Submit the fixed-size entry, including the size needed to reverse."""

        assert self.instrument is not None
        size_multiplier = float(self.config.trade_size) * (2.0 if reversing else 1.0)
        quantity = self._position_quantity(self._previous_close or 0.0, size_multiplier)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def _position_quantity(self, price: float, size_multiplier: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=size_multiplier,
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
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-momentum-breakout-strategy", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-bands-momentum-breakout-strategy", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                     "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                     "actual_notional":minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._previous_close = None
        self._previous_basis = None
        self._bars_in_position = 0
