from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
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


SignalSide = Literal[-1, 0, 1]


class SourceDirectionalIndex:
    """Reproduce the Pine recursive DI and trailing simple-average ADX values."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.plus_di: float | None = None
        self.minus_di: float | None = None
        self.adx: float | None = None
        self._smoothed_true_range = 0.0
        self._smoothed_plus_dm = 0.0
        self._smoothed_minus_dm = 0.0
        self._previous_high = 0.0
        self._previous_low = 0.0
        self._previous_close = 0.0
        self._dx_values: deque[float] = deque(maxlen=length)

    @property
    def initialized(self) -> bool:
        """Return whether the DI pair required by the source signal is available."""
        return self.plus_di is not None and self.minus_di is not None

    def update(self, high: float, low: float, close: float) -> None:
        """Update values and retain Pine's zero-valued first-bar history semantics."""
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        up = high - self._previous_high
        down = self._previous_low - low
        plus_dm = max(up, 0.0) if up > down else 0.0
        minus_dm = max(down, 0.0) if down > up else 0.0

        self._smoothed_true_range += true_range - self._smoothed_true_range / self.length
        self._smoothed_plus_dm += plus_dm - self._smoothed_plus_dm / self.length
        self._smoothed_minus_dm += minus_dm - self._smoothed_minus_dm / self.length

        if self._smoothed_true_range == 0.0:
            self.plus_di = None
            self.minus_di = None
            self.adx = None
        else:
            self.plus_di = 100.0 * self._smoothed_plus_dm / self._smoothed_true_range
            self.minus_di = 100.0 * self._smoothed_minus_dm / self._smoothed_true_range
            denominator = self.plus_di + self.minus_di
            if denominator == 0.0:
                self.adx = None
            else:
                dx = 100.0 * abs(self.plus_di - self.minus_di) / denominator
                self._dx_values.append(dx)
                self.adx = (
                    sum(self._dx_values) / self.length
                    if len(self._dx_values) == self.length
                    else None
                )

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        """Reset every recursive source value and prior-bar input."""
        self.plus_di = None
        self.minus_di = None
        self.adx = None
        self._smoothed_true_range = 0.0
        self._smoothed_plus_dm = 0.0
        self._smoothed_minus_dm = 0.0
        self._previous_high = 0.0
        self._previous_low = 0.0
        self._previous_close = 0.0
        self._dx_values.clear()


def source_signal(plus_di: float, minus_di: float) -> SignalSide:
    """Return the source target side, with equality producing no new entry."""
    if plus_di > minus_di:
        return 1
    if plus_di < minus_di:
        return -1
    return 0


class AdxAndDiForV4StrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 361554."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    threshold: float = 20.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 28
    trade_start_ns: PositiveInt = 1


class AdxAndDiForV4Strategy(Strategy):
    """Daily-bar DI direction strategy with source-compatible position reversals."""

    def __init__(self, config: AdxAndDiForV4StrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.directional_index = SourceDirectionalIndex(config.length)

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
        self.directional_index.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders or not self.directional_index.initialized:
            return
        assert self.directional_index.plus_di is not None
        assert self.directional_index.minus_di is not None
        target = source_signal(
            self.directional_index.plus_di,
            self.directional_index.minus_di,
        )
        current_side = self._current_side()
        if target == 0 or target == current_side or self._has_inflight_orders():
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._submit_entry(target, current_side, bar.close.as_double())

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _open_quantity(self) -> float:
        """Return the aggregate open quantity owned by this strategy."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_entry(self, target: SignalSide, current_side: SignalSide, price: float) -> None:
        """Submit a target entry, adding open size when the signal reverses."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=2.0 if current_side != 0 and current_side != target else 1.0,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx-and-di-for-v4", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx-and-di-for-v4", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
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
        self.directional_index.reset()
