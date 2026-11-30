from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class MeanReversionBollingerRationalReturnStrategyConfig(StrategyConfig, frozen=True):
    """Configure the two-hour Bollinger deviation-state strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    deviation_threshold_pct: PositiveFloat = 3.5
    equity_percent: PositiveFloat = 200.0
    warmup_days: PositiveInt = 2


class MeanReversionBollingerRationalReturnStrategy(Strategy):
    """Trade band breaks only while the persistent deviation gate is clear."""

    def __init__(self, config: MeanReversionBollingerRationalReturnStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._is_outside = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        # Registered indicators are updated before historical and live callbacks.
        self.register_indicator_for_bars(self.config.bar_type, self.bollinger)
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        direction = self._advance_state(bar.close.as_double())
        if direction == 0:
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if direction == self._current_direction():
            return

        self._reverse_to(direction, bar.close.as_double())

    def _advance_state(self, close: float) -> int:
        """Update the persistent source state and return the current signal direction."""
        if not self.bollinger.initialized:
            return 0
        self._is_outside, direction = self._next_signal(
            is_outside=self._is_outside,
            close=close,
            basis=self.bollinger.middle,
            upper=self.bollinger.upper,
            lower=self.bollinger.lower,
            deviation_threshold_pct=self.config.deviation_threshold_pct,
        )
        return direction

    @staticmethod
    def _next_signal(
        *,
        is_outside: bool,
        close: float,
        basis: float,
        upper: float,
        lower: float,
        deviation_threshold_pct: float,
    ) -> tuple[bool, int]:
        """Return updated gate state and direction, where direction is -1, 0, or 1."""
        deviation = abs(close - basis) / basis
        if deviation >= deviation_threshold_pct / 100.0:
            is_outside = True

        if is_outside and lower <= close <= upper:
            is_outside = False

        if not is_outside and close > upper:
            return is_outside, 1
        if not is_outside and close < lower:
            return is_outside, -1
        return is_outside, 0

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _equity_value(self) -> float | None:
        """Return total quote-currency account equity for source-style sizing."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        return account.balance_total(self.instrument.quote_currency).as_double()

    @staticmethod
    def _target_base_quantity(equity: float, equity_percent: float, close: float) -> float:
        """Convert a percent-of-equity target notional into base quantity."""
        return equity * equity_percent / 100.0 / close

    def _reverse_to(self, direction: int, close: float) -> None:
        """Close an opposite position and submit one market entry at target exposure."""
        assert self.instrument is not None
        equity = self._equity_value()
        if equity is None or equity <= 0.0:
            self.log.warning("Positive account equity is required for order sizing")
            return

        raw_quantity = self._target_base_quantity(equity, self.config.equity_percent, close)
        try:
            quantity = self.instrument.make_qty(raw_quantity)
        except ValueError:
            self.log.warning("Calculated order quantity is invalid for the instrument")
            return

        if self._current_direction() != 0:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id)
        elif self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._is_outside = False
