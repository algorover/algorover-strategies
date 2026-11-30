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


class BollingerBandBreakoutLongStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configure the daily long-only Bollinger Band breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 1.5
    exit_option: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 20


class BollingerBandBreakoutLongStrategy(Strategy):
    """Enter long on an upper-band crossover and exit on the selected crossunder."""

    def __init__(self, config: BollingerBandBreakoutLongStrategyConfig) -> None:
        super().__init__(config)
        if config.exit_option not in (1, 2):
            raise ValueError("exit_option must be 1 or 2")
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._previous_middle: float | None = None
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
            self._update_indicator(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        previous = self._previous_values()
        self._update_indicator(close)
        if previous is None or not self.bollinger.initialized:
            return

        previous_close, previous_upper, previous_lower, previous_middle = previous
        enter_long, exit_long = self._signals(
            previous_close=previous_close,
            close=close,
            previous_upper=previous_upper,
            upper=self.bollinger.upper,
            previous_lower=previous_lower,
            lower=self.bollinger.lower,
            previous_middle=previous_middle,
            middle=self.bollinger.middle,
            exit_option=self.config.exit_option,
        )

        has_position = bool(
            self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )
        if has_position:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                if close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0) or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
            if exit_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars_in_position = 0
            return

        if not enter_long:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        self._submit_entry(close)

    def _previous_values(self) -> tuple[float, float, float, float] | None:
        """Return the prior close and bands, or None until all prior values exist."""
        values = (
            self._previous_close,
            self._previous_upper,
            self._previous_lower,
            self._previous_middle,
        )
        if any(value is None for value in values):
            return None
        return values  # type: ignore[return-value]

    def _update_indicator(self, close: float) -> None:
        """Update close-only bands and retain their values for crossover semantics."""
        self.bollinger.update_raw(close, close, close)
        self._previous_close = close
        if self.bollinger.initialized:
            self._previous_upper = self.bollinger.upper
            self._previous_lower = self.bollinger.lower
            self._previous_middle = self.bollinger.middle

    @staticmethod
    def _signals(
        *,
        previous_close: float,
        close: float,
        previous_upper: float,
        upper: float,
        previous_lower: float,
        lower: float,
        previous_middle: float,
        middle: float,
        exit_option: int,
    ) -> tuple[bool, bool]:
        """Return the source-compatible `(enter_long, exit_long)` signal pair."""
        enter_long = previous_close <= previous_upper and close > upper
        if exit_option == 1:
            exit_long = previous_close >= previous_lower and close < lower
        elif exit_option == 2:
            exit_long = previous_close >= previous_middle and close < middle
        else:
            raise ValueError("exit_option must be 1 or 2")
        return enter_long, exit_long

    def _submit_entry(self, price: float) -> None:
        """Submit the managed long market entry."""
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def _position_quantity(self, price: float):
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
            emit_order_sizing_rejection(strategy_slug="bollinger-band-breakout-long", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-band-breakout-long", instrument_id=str(self.config.instrument_id),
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
        self._previous_middle = None
        self._bars_in_position = 0
