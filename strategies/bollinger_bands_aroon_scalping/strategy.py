from __future__ import annotations

from collections import deque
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


class BollingerBandsAroonScalpingStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configure the one-minute Bollinger and Aroon long-only strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    aroon_length: PositiveInt = 288
    confirmation: float = 90.0
    stop: float = 70.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 1440
    warmup_days: PositiveInt = 1


class BollingerBandsAroonScalpingStrategy(Strategy):
    """Trade the FMZ long signal and Aroon-based exit without added filters."""

    def __init__(self, config: BollingerBandsAroonScalpingStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_multiplier)
        self._highs: deque[float] = deque(maxlen=config.aroon_length + 1)
        self._previous_close: float | None = None
        self._previous_middle: float | None = None
        self._previous_upper: float | None = None
        self._bars_in_position = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        # Registered indicators are updated before historical and live bar callbacks.
        self.register_indicator_for_bars(self.config.bar_type, self.bollinger)
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._record_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous = self._previous_values()
        self._record_bar(bar)
        if previous is None or not self.bollinger.initialized:
            return
        if len(self._highs) < self.config.aroon_length + 1:
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        close = bar.close.as_double()
        previous_close, previous_middle, previous_upper = previous
        aroon_up = self._aroon_up(tuple(self._highs), self.config.aroon_length)
        entry_signal, exit_signal = self._signals(
            previous_close=previous_close,
            close=close,
            previous_middle=previous_middle,
            middle=self.bollinger.middle,
            previous_upper=previous_upper,
            upper=self.bollinger.upper,
            aroon_up=aroon_up,
            confirmation=self.config.confirmation,
            stop=self.config.stop,
        )

        if self.portfolio.is_net_long(self.config.instrument_id):
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                stopped = close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
            if exit_signal:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not entry_signal:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        self._enter_long(close)

    def _record_bar(self, bar: Bar) -> None:
        """Store the current high and ready Bollinger values for the next bar."""
        self._highs.append(bar.high.as_double())
        if not self.bollinger.initialized:
            return
        self._previous_close = bar.close.as_double()
        self._previous_middle = self.bollinger.middle
        self._previous_upper = self.bollinger.upper

    def _previous_values(self) -> tuple[float, float, float] | None:
        """Return prior close, middle, and upper values when all are ready."""
        values = (self._previous_close, self._previous_middle, self._previous_upper)
        if any(value is None for value in values):
            return None
        return values  # type: ignore[return-value]

    @staticmethod
    def _crossed_below(
        previous_value: float,
        previous_reference: float,
        value: float,
        reference: float,
    ) -> bool:
        """Match Pine crossunder with equality allowed only on the prior bar."""
        return value < reference and previous_value >= previous_reference

    @staticmethod
    def _aroon_up(highs: tuple[float, ...], length: int) -> float:
        """Return Pine-compatible Aroon Up from exactly length plus one highs."""
        if len(highs) != length + 1:
            raise ValueError("Aroon requires exactly length plus one highs")
        # Pine selects the most recent bar when the highest value occurs more than once.
        highest_index = max(range(len(highs)), key=lambda index: (highs[index], index))
        bars_since_high = length - highest_index
        return 100.0 * (length - bars_since_high) / length

    @classmethod
    def _signals(
        cls,
        *,
        previous_close: float,
        close: float,
        previous_middle: float,
        middle: float,
        previous_upper: float,
        upper: float,
        aroon_up: float,
        confirmation: float,
        stop: float,
    ) -> tuple[bool, bool]:
        """Return the FMZ entry and exit booleans for the current completed bar."""
        entry = cls._crossed_below(previous_close, previous_middle, close, middle)
        upper_exit = cls._crossed_below(previous_close, previous_upper, close, upper)
        return entry and aroon_up > confirmation, upper_exit or aroon_up < stop

    def _enter_long(self, close: float) -> None:
        """Submit a market buy sized to the source percentage-of-equity default."""
        assert self.instrument is not None
        quantity = self._position_quantity(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def _position_quantity(self, close: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=close, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw:self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=close,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-aroon-scalping", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-bands-aroon-scalping", instrument_id=str(self.config.instrument_id),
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
        self._highs.clear()
        self._previous_close = None
        self._previous_middle = None
        self._previous_upper = None
        self._bars_in_position = 0
