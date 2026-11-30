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


class BollingerBandsBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configure the daily close-based Bollinger Bands strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    trade_size: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 20


class BollingerBandsBreakoutStrategy(Strategy):
    """Trade strict band crossovers and exit on strict basis crossovers."""

    def __init__(self, config: BollingerBandsBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._previous_close: float | None = None
        self._previous_basis: float | None = None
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
            self._update_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        previous = self._previous_values()
        self._update_state(close)
        if previous is None or not self.bollinger.initialized:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        previous_close, previous_basis, previous_upper, previous_lower = previous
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
        target_direction = self._target_direction(
            current_direction=current_direction,
            previous_close=previous_close,
            close=close,
            previous_basis=previous_basis,
            basis=self.bollinger.middle,
            previous_upper=previous_upper,
            upper=self.bollinger.upper,
            previous_lower=previous_lower,
            lower=self.bollinger.lower,
        )
        if target_direction == current_direction:
            return
        if target_direction == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = OrderSide.BUY if target_direction == 1 else OrderSide.SELL
        self._submit_market_order(side, close, float(self.config.trade_size) * (2.0 if current_direction != 0 else 1.0))

    def _update_state(self, close: float) -> None:
        """Update the indicator and retain the latest initialized comparison state."""
        self.bollinger.update_raw(close, close, close)
        if not self.bollinger.initialized:
            return
        self._previous_close = close
        self._previous_basis = self.bollinger.middle
        self._previous_upper = self.bollinger.upper
        self._previous_lower = self.bollinger.lower

    def _previous_values(self) -> tuple[float, float, float, float] | None:
        """Return close, basis, upper, and lower values for the prior ready bar."""
        values = (
            self._previous_close,
            self._previous_basis,
            self._previous_upper,
            self._previous_lower,
        )
        if any(value is None for value in values):
            return None
        return values  # type: ignore[return-value]

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    @staticmethod
    def _crossed_above(
        previous_value: float,
        previous_reference: float,
        value: float,
        reference: float,
    ) -> bool:
        """Match Pine crossover with equality allowed only on the prior bar."""
        return value > reference and previous_value <= previous_reference

    @staticmethod
    def _crossed_below(
        previous_value: float,
        previous_reference: float,
        value: float,
        reference: float,
    ) -> bool:
        """Match Pine crossunder with equality allowed only on the prior bar."""
        return value < reference and previous_value >= previous_reference

    @classmethod
    def _target_direction(
        cls,
        *,
        current_direction: int,
        previous_close: float,
        close: float,
        previous_basis: float,
        basis: float,
        previous_upper: float,
        upper: float,
        previous_lower: float,
        lower: float,
    ) -> int:
        """Return the final direction after the source's ordered entry and exit rules."""
        if cls._crossed_above(previous_close, previous_upper, close, upper):
            return 1
        if cls._crossed_below(previous_close, previous_lower, close, lower):
            return -1
        if current_direction == 1 and cls._crossed_below(
            previous_close,
            previous_basis,
            close,
            basis,
        ):
            return 0
        if current_direction == -1 and cls._crossed_above(
            previous_close,
            previous_basis,
            close,
            basis,
        ):
            return 0
        return current_direction

    def _submit_market_order(self, side: OrderSide, price: float, size_multiplier: float) -> None:
        """Submit one managed entry or reversal market order."""
        assert self.instrument is not None
        quantity = self._position_quantity(price, size_multiplier)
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
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-breakout-strategy", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-bands-breakout-strategy", instrument_id=str(self.config.instrument_id),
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
        self._previous_upper = None
        self._previous_lower = None
        self._bars_in_position = 0
