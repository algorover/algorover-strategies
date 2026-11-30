from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta
from statistics import fmean

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def cci(values: tuple[float, ...]) -> float | None:
    """Return Pine-compatible CCI for a complete source window."""

    if not values:
        return None
    average = fmean(values)
    mean_deviation = fmean(abs(value - average) for value in values)
    if mean_deviation <= 1e-12:
        return 0.0
    return (values[-1] - average) / (0.015 * mean_deviation)


class TimeframeCci:
    """Aggregate base bars and expose the latest confirmed timeframe CCI."""

    def __init__(self, timeframe_minutes: int, length: int) -> None:
        self.timeframe_minutes = timeframe_minutes
        self._values: deque[float] = deque(maxlen=length)
        self._bucket: int | None = None
        self._high = 0.0
        self._low = 0.0
        self._close = 0.0
        self.value: float | None = None

    def update(self, timestamp_ns: int, high: float, low: float, close: float) -> None:
        """Consume one bar; completed buckets update ``value`` as gaps-off data."""

        minute_ns = 60_000_000_000
        # Bar timestamps mark interval closes, so a boundary bar belongs to the bucket just completed.
        bucket = (timestamp_ns - 1) // (self.timeframe_minutes * minute_ns)
        if self._bucket is None:
            self._start(bucket, high, low, close)
            return
        if bucket == self._bucket:
            self._high = max(self._high, high)
            self._low = min(self._low, low)
            self._close = close
            return
        self._finish()
        self._start(bucket, high, low, close)

    def _start(self, bucket: int, high: float, low: float, close: float) -> None:
        self._bucket = bucket
        self._high = high
        self._low = low
        self._close = close

    def _finish(self) -> None:
        self._values.append((self._high + self._low + self._close) / 3.0)
        if len(self._values) == self._values.maxlen:
            self.value = cci(tuple(self._values))

    def reset(self) -> None:
        self._values.clear()
        self._bucket = None
        self.value = None


class CciMtfObOsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 363582 migration."""

    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    cci_length: PositiveInt = 20
    overbought: float = 100.0
    oversold: float = -100.0
    timeframe_1_minutes: PositiveInt = 15
    timeframe_2_minutes: PositiveInt = 30
    timeframe_3_minutes: PositiveInt = 60
    timeframe_4_minutes: PositiveInt = 120
    timeframe_5_minutes: PositiveInt = 240
    evaluation_minutes: PositiveInt = 720
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5


class CciMtfObOs(Strategy):
    """Trade when all five confirmed timeframe CCI values reach one extreme.

    The FMZ code enters long on overbought and short on oversold, despite its
    prose describing the conventional opposite direction. This implementation
    preserves the executable code. Opposite entries reverse the net position;
    repeated entries in the current direction are ignored.
    """

    def __init__(self, config: CciMtfObOsConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be lower than overbought")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        timeframes = (
            config.timeframe_1_minutes,
            config.timeframe_2_minutes,
            config.timeframe_3_minutes,
            config.timeframe_4_minutes,
            config.timeframe_5_minutes,
        )
        self.instrument: Instrument | None = None
        self._indicators = [TimeframeCci(int(minutes), int(config.cci_length)) for minutes in timeframes]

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if not self._update(bar) or self._has_pending():
            return
        values = [indicator.value for indicator in self._indicators]
        if any(value is None for value in values):
            return
        overbought = all(float(value) >= self.config.overbought for value in values)
        oversold = all(float(value) <= self.config.oversold for value in values)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if overbought and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif oversold and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update(self, bar: Bar) -> bool:
        """Update all CCI streams and return whether a new chart bucket began."""

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        for indicator in self._indicators:
            indicator.update(bar.ts_event, high, low, close)
        evaluation_ns = int(self.config.evaluation_minutes) * 60_000_000_000
        return bar.ts_event % evaluation_ns == 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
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
                strategy_slug="cci-mtf-ob-os", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-mtf-ob-os", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity
    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for indicator in self._indicators:
            indicator.reset()

        return True
