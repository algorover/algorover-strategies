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


class BollingerBandsDynamicBreakoutConfig(ManagedStrategyConfig, frozen=True):
    """Configuration matching the FMZ hourly close-price strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 34
    multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 3


class BollingerBandsDynamicBreakout(Strategy):
    """Trade close-price crossovers of dynamic Bollinger Bands in both directions."""

    def __init__(self, config: BollingerBandsDynamicBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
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
            self._update_indicator_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        previous = self._update_indicator_state(close)
        if previous is None or not self.bollinger.initialized:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        previous_close, previous_upper, previous_lower = previous
        current_direction = self._current_direction()
        if current_direction != 0:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                stopped = (current_direction > 0 and close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)) or (
                    current_direction < 0 and close >= entry * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
        else:
            self._bars_in_position = 0
        crosses_above_upper = self._crosses_above(
            previous_close,
            previous_upper,
            close,
            self.bollinger.upper,
        )
        crosses_below_upper = self._crosses_below(
            previous_close,
            previous_upper,
            close,
            self.bollinger.upper,
        )
        crosses_above_lower = self._crosses_above(
            previous_close,
            previous_lower,
            close,
            self.bollinger.lower,
        )
        crosses_below_lower = self._crosses_below(
            previous_close,
            previous_lower,
            close,
            self.bollinger.lower,
        )

        if self.portfolio.is_net_long(self.config.instrument_id):
            if crosses_below_lower:
                self._reverse(close, OrderSide.SELL)
            elif crosses_below_upper:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            if crosses_above_upper:
                self._reverse(close, OrderSide.BUY)
            elif crosses_above_lower:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_flat(self.config.instrument_id):
            if crosses_above_upper:
                self._enter(close, OrderSide.BUY)
            elif crosses_below_lower:
                self._enter(close, OrderSide.SELL)

    def _current_direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _update_indicator_state(
        self,
        close: float,
    ) -> tuple[float, float, float] | None:
        """Update bands and return the prior close, upper band, and lower band."""
        previous = None
        if (
            self._previous_close is not None
            and self._previous_upper is not None
            and self._previous_lower is not None
        ):
            previous = (
                self._previous_close,
                self._previous_upper,
                self._previous_lower,
            )

        self.bollinger.update_raw(close, close, close)
        self._previous_close = close
        self._previous_upper = self.bollinger.upper
        self._previous_lower = self.bollinger.lower
        return previous

    @staticmethod
    def _crosses_above(
        previous_value: float,
        previous_threshold: float,
        value: float,
        threshold: float,
    ) -> bool:
        """Return whether value crossed strictly above a moving threshold."""
        return previous_value <= previous_threshold and value > threshold

    @staticmethod
    def _crosses_below(
        previous_value: float,
        previous_threshold: float,
        value: float,
        threshold: float,
    ) -> bool:
        """Return whether value crossed strictly below a moving threshold."""
        return previous_value >= previous_threshold and value < threshold

    def _reverse(self, price: float, order_side: OrderSide) -> None:
        """Close the current side and submit the opposite FMZ entry signal."""
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(price, order_side)

    def _enter(self, price: float, order_side: OrderSide) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=order_side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def _position_quantity(self, price: float):
        """Return the equity-sized quantity, or None when sizing is unavailable."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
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
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-dynamic-breakout", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bollinger-bands-dynamic-breakout", instrument_id=str(self.config.instrument_id),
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
        self._previous_upper = None
        self._previous_lower = None
        self._bars_in_position = 0
