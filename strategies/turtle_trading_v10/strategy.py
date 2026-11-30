from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class TurtleTradingV10Config(StrategyConfig, frozen=True):
    """Configuration matching the numeric defaults in FMZ strategy 132298."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 26
    entry_period: PositiveInt = 20
    exit_period: PositiveInt = 10
    risk_fraction: PositiveFloat = 0.01
    pyramid_interval_atr: PositiveFloat = 0.5
    stop_atr: PositiveFloat = 2.0
    max_units: PositiveInt = 4
    warmup_days: PositiveInt = 27


class TurtleTradingV10(Strategy):
    """Bidirectional daily Turtle strategy with ATR-sized pyramiding.

    Channels exclude the current bar so an OHLC bar can represent an FMZ
    crossover without using its own high or low as the breakout threshold.
    """

    def __init__(self, config: TurtleTradingV10Config) -> None:
        super().__init__(config)
        if config.exit_period >= config.entry_period:
            raise ValueError("exit_period must be less than entry_period")

        self.instrument: Instrument | None = None
        self._highs: deque[float] = deque(maxlen=config.entry_period)
        self._lows: deque[float] = deque(maxlen=config.entry_period)
        self._true_ranges: deque[float] = deque(maxlen=config.atr_period)
        self._previous_close: float | None = None
        self._reference_price: float | None = None
        self._unit_count = 0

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        entry_ready = len(self._highs) == self.config.entry_period
        exit_ready = len(self._highs) >= self.config.exit_period
        entry_upper = max(self._highs) if entry_ready else None
        entry_lower = min(self._lows) if entry_ready else None
        exit_upper = max(list(self._highs)[-self.config.exit_period :]) if exit_ready else None
        exit_lower = min(list(self._lows)[-self.config.exit_period :]) if exit_ready else None

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(self._previous_close - high),
                abs(self._previous_close - low),
            )
        self._true_ranges.append(true_range)
        atr = (
            sum(self._true_ranges) / self.config.atr_period
            if len(self._true_ranges) == self.config.atr_period
            else None
        )

        if trade and entry_ready and exit_ready and atr is not None:
            self._trade_bar(
                close=close,
                high=high,
                low=low,
                atr=atr,
                entry_upper=entry_upper,
                entry_lower=entry_lower,
                exit_upper=exit_upper,
                exit_lower=exit_lower,
            )

        self._highs.append(high)
        self._lows.append(low)
        self._previous_close = close

    def _trade_bar(
        self,
        *,
        close: float,
        high: float,
        low: float,
        atr: float,
        entry_upper: float,
        entry_lower: float,
        exit_upper: float,
        exit_lower: float,
    ) -> None:
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._unit_count = 0
            self._reference_price = None
        position = "long" if is_long else "short" if is_short else "flat"
        reference = self._reference_price if self._reference_price is not None else close
        action = self._decide_action(
            position=position,
            close=close,
            high=high,
            low=low,
            atr=atr,
            reference=reference,
            entry_upper=entry_upper,
            entry_lower=entry_lower,
            exit_upper=exit_upper,
            exit_lower=exit_lower,
            unit_count=self._unit_count,
            max_units=self.config.max_units,
            pyramid_interval_atr=self.config.pyramid_interval_atr,
            stop_atr=self.config.stop_atr,
        )
        if action == "enter_long" or action == "add_long":
            self._submit_unit(OrderSide.BUY, close, atr)
        elif action == "enter_short" or action == "add_short":
            self._submit_unit(OrderSide.SELL, close, atr)
        elif action == "exit":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    @staticmethod
    def _decide_action(
        *,
        position: str,
        close: float,
        high: float,
        low: float,
        atr: float,
        reference: float,
        entry_upper: float,
        entry_lower: float,
        exit_upper: float,
        exit_lower: float,
        unit_count: int,
        max_units: int,
        pyramid_interval_atr: float,
        stop_atr: float,
    ) -> str:
        """Return one deterministic order action for a completed source bar."""
        if position == "flat":
            if close > entry_upper:
                return "enter_long"
            if close < entry_lower:
                return "enter_short"
            return "hold"
        if position == "long":
            if close <= reference - stop_atr * atr or low < exit_lower:
                return "exit"
            if close >= reference + pyramid_interval_atr * atr and unit_count < max_units:
                return "add_long"
            return "hold"
        if close >= reference + stop_atr * atr or high > exit_upper:
            return "exit"
        if close <= reference - pyramid_interval_atr * atr and unit_count < max_units:
            return "add_short"
        return "hold"

    def _submit_unit(self, side: OrderSide, reference_price: float, atr: float) -> None:
        quantity = self._unit_quantity(atr)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._reference_price = reference_price
        self._unit_count += 1

    def _unit_quantity(self, atr: float):
        """Return a one-percent volatility unit at exchange quantity precision."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
            return None

        multiplier = float(self.instrument.multiplier)
        raw_quantity = balance.as_double() * self.config.risk_fraction / (atr * multiplier)
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_quantity}")
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._reference_price = None
        self._unit_count = 0
