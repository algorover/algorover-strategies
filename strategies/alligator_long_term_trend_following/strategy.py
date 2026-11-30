from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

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


class PineSmma:
    """Track a Pine-compatible SMMA with an SMA seed and recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, source: float) -> float | None:
        """Return the next SMMA value or None until the SMA seed is complete."""
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        self.value = ((self.period - 1.0) * self.value + source) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class ValueHistory:
    """Retain enough optional values for Pine-style historical indexing."""

    def __init__(self, max_bars_ago: int) -> None:
        self._limit = max_bars_ago + 1
        self._values: list[float | None] = []

    def append(self, value: float | None) -> None:
        self._values.append(value)
        if len(self._values) > self._limit:
            del self._values[0]

    def bars_ago(self, offset: int) -> float | None:
        """Return the value at the requested offset or None when unavailable."""
        index = len(self._values) - 1 - offset
        return self._values[index] if index >= 0 else None

    def reset(self) -> None:
        self._values.clear()


@dataclass(frozen=True)
class AlligatorSignal:
    """Represent source entry and exit conditions for one completed bar."""

    long_entry: bool
    long_exit: bool


class AlligatorState:
    """Calculate shifted Alligator lines and the source hungry-mouth condition."""

    def __init__(
        self,
        *,
        jaw_period: int,
        jaw_shift: int,
        teeth_period: int,
        teeth_shift: int,
        lips_period: int,
        lips_shift: int,
    ) -> None:
        self.jaw = PineSmma(jaw_period)
        self.teeth = PineSmma(teeth_period)
        self.lips = PineSmma(lips_period)
        self.jaw_shift = jaw_shift
        self.teeth_shift = teeth_shift
        self.lips_shift = lips_shift
        self._jaw = ValueHistory(max(jaw_shift, 5, 3))
        self._teeth = ValueHistory(max(teeth_shift, 2))
        self._lips = ValueHistory(lips_shift)

    def update(self, *, high: float, low: float, close: float) -> AlligatorSignal | None:
        """Return conditions after updating all lines with the current HL2 value."""
        source = (high + low) / 2.0
        jaw_now = self.jaw.update(source)
        teeth_now = self.teeth.update(source)
        lips_now = self.lips.update(source)
        self._jaw.append(jaw_now)
        self._teeth.append(teeth_now)
        self._lips.append(lips_now)

        jaw = self._jaw.bars_ago(self.jaw_shift)
        teeth = self._teeth.bars_ago(self.teeth_shift)
        lips = self._lips.bars_ago(self.lips_shift)
        jaw_five = self._jaw.bars_ago(5)
        jaw_three = self._jaw.bars_ago(3)
        teeth_two = self._teeth.bars_ago(2)
        required = (
            jaw,
            teeth,
            lips,
            jaw_now,
            teeth_now,
            lips_now,
            jaw_five,
            jaw_three,
            teeth_two,
        )
        if any(value is None for value in required):
            return None

        assert jaw is not None and teeth is not None and lips is not None
        assert teeth_now is not None and lips_now is not None
        assert jaw_five is not None and jaw_three is not None and teeth_two is not None
        low_above = low > jaw and low > teeth and low > lips
        hungry = lips_now > jaw_five and lips_now > teeth_two and teeth_now > jaw_three
        return AlligatorSignal(
            long_entry=low_above and hungry,
            long_exit=close < jaw,
        )

    def reset(self) -> None:
        self.jaw.reset()
        self.teeth.reset()
        self.lips.reset()
        self._jaw.reset()
        self._teeth.reset()
        self._lips.reset()


class AlligatorLongTermTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Alligator long-term trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    jaw_period: PositiveInt = 13
    jaw_shift: PositiveInt = 8
    teeth_period: PositiveInt = 8
    teeth_shift: PositiveInt = 5
    lips_period: PositiveInt = 5
    lips_shift: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 30


class AlligatorLongTermTrendFollowing(Strategy):
    """Enter long on an open bullish Alligator and exit below shifted Jaw."""

    def __init__(self, config: AlligatorLongTermTrendFollowingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.alligator = AlligatorState(
            jaw_period=config.jaw_period,
            jaw_shift=config.jaw_shift,
            teeth_period=config.teeth_period,
            teeth_shift=config.teeth_shift,
            lips_period=config.lips_period,
            lips_shift=config.lips_shift,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update(bar)
        if signal is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and signal.long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif signal.long_entry and not is_long:
            self._enter_long(bar.close.as_double())

    def _update(self, bar: Bar) -> AlligatorSignal | None:
        return self.alligator.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="alligator_long_term_trend_following", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="alligator_long_term_trend_following", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.alligator.reset()
