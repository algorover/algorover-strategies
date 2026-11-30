from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def evaluate_signals(
    *,
    previous_close: float,
    close: float,
    low: float,
    previous_emas: tuple[float, float, float, float, float],
    current_emas: tuple[float, float, float, float, float],
) -> dict[str, bool]:
    """Return the source entry and exit flags for one completed bar."""
    previous_ema5, previous_ema8, previous_ema13, previous_ema21, previous_ema50 = (
        previous_emas
    )
    ema5, ema8, ema13, ema21, ema50 = current_emas

    def crossed_above(previous_left: float, left: float, previous_right: float, right: float) -> bool:
        return previous_left <= previous_right and left > right

    def crossed_below(previous_left: float, left: float, previous_right: float, right: float) -> bool:
        return previous_left >= previous_right and left < right

    return {
        "step1": crossed_above(previous_ema5, ema5, previous_ema8, ema8),
        "step2": crossed_above(previous_ema5, ema5, previous_ema13, ema13),
        "step3": crossed_above(previous_ema8, ema8, previous_ema21, ema21),
        "pullback": low <= ema50 or close <= ema50,
        "above_ema50": crossed_above(previous_close, close, previous_ema50, ema50),
        "half_close": crossed_below(previous_ema5, ema5, previous_ema13, ema13),
        "full_close": crossed_below(previous_ema8, ema8, previous_ema21, ema21),
        "all_below": close < ema50 and ema5 < ema50 and ema8 < ema50,
    }


class DynamicMultiPeriodEmaPullbackConfig(StrategyConfig, frozen=True):
    """Configuration matching the numeric inputs and sizing of the FMZ source."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema5_period: PositiveInt = 5
    ema8_period: PositiveInt = 8
    ema13_period: PositiveInt = 13
    ema21_period: PositiveInt = 21
    ema50_period: PositiveInt = 50
    full_position_qty: PositiveFloat = 100.0
    warmup_days: PositiveInt = 50


class DynamicMultiPeriodEmaPullback(Strategy):
    """Build and reduce a long position with five EMA crossover rules."""

    def __init__(self, config: DynamicMultiPeriodEmaPullbackConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._validate_warmup()
        periods = (
            config.ema5_period,
            config.ema8_period,
            config.ema13_period,
            config.ema21_period,
            config.ema50_period,
        )
        self._emas = tuple(ExponentialMovingAverage(period) for period in periods)
        self._previous_close: float | None = None
        # The source addresses entries by ID. This map preserves those virtual legs
        # while the venue uses a single net position.
        self._entry_legs: dict[str, float] = {}

    def _validate_warmup(self) -> None:
        longest_period = max(
            self.config.ema5_period,
            self.config.ema8_period,
            self.config.ema13_period,
            self.config.ema21_period,
            self.config.ema50_period,
        )
        required = self.config.bar_type.spec.timedelta * longest_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days provides {available}, but at least {required} is required")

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        indicators_ready = all(indicator.initialized for indicator in self._emas)
        previous_emas = tuple(indicator.value for indicator in self._emas)
        previous_close = self._previous_close
        close = bar.close.as_double()
        self._update_indicators(close)
        if not indicators_ready or previous_close is None or self._has_pending_orders():
            return

        current_emas = tuple(indicator.value for indicator in self._emas)
        signals = evaluate_signals(
            previous_close=previous_close,
            close=close,
            low=bar.low.as_double(),
            previous_emas=previous_emas,
            current_emas=current_emas,
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long and self._entry_legs:
            self._entry_legs.clear()

        # Pine evaluates every condition against the same pre-order position state.
        open_count = len(self._entry_legs)
        if signals["step1"] and open_count == 0:
            self._submit_entry("Step1", 0.2)
        if signals["step2"] and open_count < 2:
            self._submit_entry("Step2", 0.2)
        if signals["step3"] and open_count < 3:
            self._submit_entry("Step3", 0.4)
        if signals["pullback"] and open_count == 0:
            self._submit_entry("Pullback", 0.2)
        if signals["above_ema50"] and open_count < 4:
            self._submit_entry("Above50", 0.2)

        if signals["all_below"] and open_count > 0:
            self._close_all()
            return

        if signals["half_close"]:
            if open_count >= 3:
                self._close_leg("Step3")
            elif open_count == 2:
                self._close_leg("Step2")
            elif open_count == 1:
                self._close_leg("Step1")
        if signals["full_close"]:
            self._close_all()

    def _update_indicators(self, close: float) -> None:
        for indicator in self._emas:
            indicator.update_raw(close)
        self._previous_close = close

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, entry_id: str, fraction: float) -> None:
        if entry_id in self._entry_legs:
            return
        quantity_value = self.config.full_position_qty * fraction
        quantity = self.instrument.make_qty(quantity_value, round_down=True)  # type: ignore[union-attr]
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._entry_legs[entry_id] = quantity_value
        self.submit_order(order)

    def _close_leg(self, entry_id: str) -> None:
        quantity_value = self._entry_legs.get(entry_id)
        if quantity_value is None:
            return
        quantity = self.instrument.make_qty(quantity_value, round_down=True)  # type: ignore[union-attr]
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            reduce_only=True,
        )
        del self._entry_legs[entry_id]
        self.submit_order(order)

    def _close_all(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_legs.clear()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self._close_all()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for indicator in self._emas:
            indicator.reset()
        self._previous_close = None
        self._entry_legs.clear()
