from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class AtrTrailingStop:
    """Maintain the source trailing stop from confirmed close prices."""

    def __init__(self, multiplier: float, atr_period: int) -> None:
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.multiplier = multiplier
        self.atr = WilderAtr(atr_period)
        self.value: float | None = None
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, *, high: float, low: float, close: float) -> None:
        self.atr.update(high, low, close)
        if self.atr.value is None:
            self._previous_close = close
            return

        loss = self.multiplier * self.atr.value
        previous_stop = self.value if self.value is not None else 0.0
        previous_close = self._previous_close if self._previous_close is not None else close
        if close > previous_stop and previous_close > previous_stop:
            self.value = max(previous_stop, close - loss)
        elif close < previous_stop and previous_close < previous_stop:
            self.value = min(previous_stop, close + loss)
        elif close > previous_stop:
            self.value = close - loss
        else:
            self.value = close + loss
        self._previous_close = close

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self._previous_close = None


def next_source_side(
    *,
    previous_close: float,
    previous_stop: float,
    close: float,
    current_side: PositionSide,
) -> PositionSide:
    """Return the persistent Pine position state after the current bar."""
    if previous_close < previous_stop and close > previous_stop:
        return 1
    if previous_close > previous_stop and close < previous_stop:
        return -1
    return current_side


class AtrSmoothedConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 365078."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 21
    atr_multiplier: PositiveFloat = 6.3
    smooth_period: PositiveInt = 100
    warmup_days: PositiveInt = 9
    trade_start_ns: PositiveInt = 1


class AtrSmoothedStrategy(Strategy):
    """Trade the source ATR trailing-stop direction on confirmed bars."""

    def __init__(self, config: AtrSmoothedConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.trailing_stop = AtrTrailingStop(config.atr_multiplier, config.atr_period)
        self._previous_close: float | None = None
        self._previous_stop: float | None = None
        self._source_side: PositionSide = 0
        self._entered_side: PositionSide = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_stop = self._previous_stop

        self.trailing_stop.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        stop = self.trailing_stop.value

        if previous_close is not None and previous_stop is not None:
            self._source_side = next_source_side(
                previous_close=previous_close,
                previous_stop=previous_stop,
                close=close,
                current_side=self._source_side,
            )

        # Warm-up updates source state, while entry state starts at the trade boundary.
        if allow_orders and self._source_side != 0 and self._source_side != self._entered_side:
            self._submit_market_target(self._source_side)
            self._entered_side = self._source_side

        self._previous_close = close
        self._previous_stop = stop

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_market_target(self, target: PositionSide) -> None:
        """Submit an entry and include open size when reversing direction."""
        assert self.instrument is not None
        price = self._previous_close or 1.0
        equity, gross, reserved = sizing_snapshot(self, price)
        decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, order_fraction=float(self.config.order_fraction), leverage=float(self.config.leverage), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price)
        raw_quantity = decision.target_notional / price
        current_side = self._current_side()
        if current_side != 0 and current_side != target:
            raw_quantity += self._open_quantity()
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Quantity violates instrument precision")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.trailing_stop.reset()
        self._previous_close = None
        self._previous_stop = None
        self._source_side = 0
        self._entered_side = 0
