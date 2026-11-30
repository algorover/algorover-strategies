from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def faytterro_cr(values: list[float], length: int) -> float | None:
    """Return the Pine-compatible triangular convergence rate."""
    window = 2 * length - 1
    if length < 1 or len(values) < window:
        return None
    recent = values[-window:]
    weighted = 0.0
    for offset, value in enumerate(reversed(recent)):
        weight = length - abs(offset - (length - 1))
        weighted += value * weight
    return weighted / float(length * length)


def faytterro_raw_signal(
    cr_values: list[float],
    length: int,
) -> tuple[bool, bool]:
    """Return the raw long and short turns produced by the estimator curve."""
    if length < 1 or len(cr_values) < max(length + 1, 3):
        return False, False
    current = cr_values[-1]
    previous = cr_values[-2]
    two_back = cr_values[-3]

    def curve(index: int) -> float:
        curvature = current - 2.0 * previous + two_back
        slope = previous - two_back
        return index * (index - 1) * curvature / 2.0 + index * slope + two_back

    farther = curve(length + 6)
    nearer = curve(length + 5)
    historical = cr_values[-(length + 1)]
    return farther > nearer and farther < historical, farther < nearer and farther > historical


class FaytterroEstimatorConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    estimator_length: PositiveInt = 10
    different_direction_gap: float = 500.0
    same_direction_gap: float = 500.0
    strong_entry_size: PositiveInt = 10
    warmup_days: PositiveInt = 120


class FaytterroEstimator(Strategy):
    """Trade Faytterro Estimator turns with the source gap and sizing rules.

    The FMZ source uses daily HLC3 bars, pyramids same-direction entries, and
    relies on opposite entries for position reversal. It defines no stop loss
    or take profit.
    """

    _REFERENCE_WINDOW = 100

    def __init__(self, config: FaytterroEstimatorConfig) -> None:
        super().__init__(config)
        if int(config.estimator_length) > 246:
            raise ValueError("estimator_length must be <= 246")
        if config.different_direction_gap < 0.0:
            raise ValueError("different_direction_gap must be >= 0")
        if config.same_direction_gap < 0.0:
            raise ValueError("same_direction_gap must be >= 0")

        length = int(config.estimator_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sources: deque[float] = deque(maxlen=2 * length - 1)
        self._cr_values: deque[float] = deque(maxlen=length + 1)
        self._buy_references: deque[float] = deque(maxlen=self._REFERENCE_WINDOW)
        self._sell_references: deque[float] = deque(maxlen=self._REFERENCE_WINDOW)
        self._last_buy_source: float | None = None
        self._last_sell_source: float | None = None
        self._last_raw_signal_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        strong_long, strong_short, long_signal, short_signal = self._advance(bar)
        if self._has_pending() or (not long_signal and not short_signal):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if strong_long:
                self._enter(OrderSide.BUY, int(self.config.strong_entry_size))
            self._enter(OrderSide.BUY, 1)
        elif short_signal:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if strong_short:
                self._enter(OrderSide.SELL, int(self.config.strong_entry_size))
            self._enter(OrderSide.SELL, 1)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = (high + low + close) / 3.0
        self._sources.append(source)

        length = int(self.config.estimator_length)
        current_cr = faytterro_cr(list(self._sources), length)
        if current_cr is None:
            return False, False, False, False
        self._cr_values.append(current_cr)
        raw_long, raw_short = faytterro_raw_signal(list(self._cr_values), length)

        if raw_long:
            self._last_buy_source = source
        if raw_short:
            self._last_sell_source = source
        if self._last_buy_source is not None:
            self._buy_references.append(self._last_buy_source)
        if self._last_sell_source is not None:
            self._sell_references.append(self._last_sell_source)

        previous_signal_close = self._last_raw_signal_close
        sell_ceiling = max(self._sell_references) if self._sell_references else None
        buy_floor = min(self._buy_references) if self._buy_references else None
        same_gap = float(self.config.same_direction_gap)
        different_gap = float(self.config.different_direction_gap)

        long_gap_ok = previous_signal_close is not None and close < previous_signal_close - same_gap
        short_gap_ok = previous_signal_close is not None and close > previous_signal_close + same_gap
        long_signal = bool(
            raw_long
            and long_gap_ok
            and sell_ceiling is not None
            and close < sell_ceiling - different_gap
        )
        short_signal = bool(
            raw_short
            and short_gap_ok
            and buy_floor is not None
            and close > buy_floor + different_gap
        )
        strong_long = bool(
            raw_long
            and long_gap_ok
            and sell_ceiling is not None
            and close < sell_ceiling - different_gap * 3.0
        )
        strong_short = bool(
            raw_short
            and short_gap_ok
            and buy_floor is not None
            and close > buy_floor + different_gap * 3.0
        )

        if raw_long or raw_short:
            self._last_raw_signal_close = close
        return strong_long, strong_short, long_signal, short_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, units: int) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(units)
        except ValueError:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sources.clear()
        self._cr_values.clear()
        self._buy_references.clear()
        self._sell_references.clear()
        self._last_buy_source = None
        self._last_sell_source = None
        self._last_raw_signal_close = None
