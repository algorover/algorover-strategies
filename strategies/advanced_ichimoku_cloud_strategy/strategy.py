"""FMZ Advanced Ichimoku Cloud strategy using completed daily bars."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def cloud_direction(lead_line_1: float, lead_line_2: float) -> str | None:
    """Return the source direction from the ordering of the two cloud lines."""
    if lead_line_1 > lead_line_2:
        return "LONG"
    if lead_line_1 < lead_line_2:
        return "SHORT"
    return None


def ichimoku_signal(
    *,
    conversion: float,
    base: float,
    leading_span_b: float,
    pivot_1: float,
    pivot_2: float,
) -> str | None:
    """Build both FMZ cloud lines and return their directional ordering."""
    lead_line_1 = (conversion + base + pivot_1) / 3.0
    lead_line_2 = (pivot_2 + leading_span_b) / 2.0
    return cloud_direction(lead_line_1, lead_line_2)


class _DonchianMidpoint:
    """Maintain a bounded high-low window and return its midpoint when ready."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        """Add one completed bar and return the current Donchian midpoint."""
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0


class AdvancedIchimokuCloudStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving all representable FMZ numeric inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    leading_span_b_period: PositiveInt = 52
    pivot_period_1: PositiveInt = 17
    pivot_period_2: PositiveInt = 39
    displacement: PositiveInt = 26
    multiplier_1: PositiveFloat = 1.618
    multiplier_2: PositiveFloat = 0.618
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 52


class AdvancedIchimokuCloudStrategy(Strategy):
    """Reverse between long and short when the FMZ cloud ordering changes.

    Displacement and Fibonacci multipliers only affect source plots and never
    participate in its entry conditions. They remain configurable so the
    migrated interface preserves every numeric FMZ input. The source submits no
    stop-loss or take-profit order and uses Pine's default fixed quantity of one.
    """

    def __init__(self, config: AdvancedIchimokuCloudStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._reset_windows()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signal = self._update_signal(bar)
        if signal is None:
            return
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ) or self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ):
            return
        if signal == "LONG" and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signal == "SHORT" and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Update all five Donchian series and return the source cloud signal."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        conversion = self._conversion.update(high, low)
        base = self._base.update(high, low)
        leading_span_b = self._leading_span_b.update(high, low)
        pivot_1 = self._pivot_1.update(high, low)
        pivot_2 = self._pivot_2.update(high, low)
        if None in (conversion, base, leading_span_b, pivot_1, pivot_2):
            return None
        assert conversion is not None and base is not None
        assert leading_span_b is not None and pivot_1 is not None and pivot_2 is not None
        return ichimoku_signal(
            conversion=conversion,
            base=base,
            leading_span_b=leading_span_b,
            pivot_1=pivot_1,
            pivot_2=pivot_2,
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit the source-equivalent fixed-size market entry."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="advanced-ichimoku-cloud-strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="advanced-ichimoku-cloud-strategy", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

    def _reset_windows(self) -> None:
        """Recreate all rolling windows from the configured source periods."""
        self._conversion = _DonchianMidpoint(self.config.conversion_period)
        self._base = _DonchianMidpoint(self.config.base_period)
        self._leading_span_b = _DonchianMidpoint(self.config.leading_span_b_period)
        self._pivot_1 = _DonchianMidpoint(self.config.pivot_period_1)
        self._pivot_2 = _DonchianMidpoint(self.config.pivot_period_2)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._reset_windows()
