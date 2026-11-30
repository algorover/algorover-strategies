from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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


SignalSide = Literal[-1, 0, 1]


class WilderRma:
    """Calculate Pine-style recursive moving averages with an SMA seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        """Return the updated average, or None until the seed is complete."""
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceAdx:
    """Reproduce the source directional movement and two-stage ADX smoothing."""

    def __init__(self, directional_length: int, smoothing_length: int) -> None:
        self._true_range = WilderRma(directional_length)
        self._plus_dm = WilderRma(directional_length)
        self._minus_dm = WilderRma(directional_length)
        self._adx = WilderRma(smoothing_length)
        self.value: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Update the source ADX and return None while either RMA is warming."""
        if self._previous_close is None:
            self._remember(high, low, close)
            return None
        assert self._previous_high is not None
        assert self._previous_low is not None
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        up = high - self._previous_high
        down = self._previous_low - low
        smoothed_range = self._true_range.update(true_range)
        smoothed_plus = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
        smoothed_minus = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
        self._remember(high, low, close)
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None
        plus = 100.0 * smoothed_plus / smoothed_range if smoothed_range else 0.0
        minus = 100.0 * smoothed_minus / smoothed_range if smoothed_range else 0.0
        denominator = plus + minus
        dx = 100.0 * abs(plus - minus) / (denominator if denominator else 1.0)
        self.value = self._adx.update(dx)
        return self.value

    def _remember(self, high: float, low: float, close: float) -> None:
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._true_range.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self.value = None
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None


class BreakoutBox:
    """Track prior-bar box levels and Pine-compatible dynamic-level crosses."""

    def __init__(self, lookback: int) -> None:
        if lookback <= 0:
            raise ValueError("lookback must be positive")
        self.lookback = lookback
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, float | None]:
        """Return (upper_cross, lower_cross, width) before storing the current bar."""
        upper = max(self._highs) if len(self._highs) == self.lookback else None
        lower = min(self._lows) if len(self._lows) == self.lookback else None
        upper_cross = self._cross(close, upper, self._previous_upper)
        lower_cross = self._cross(close, lower, self._previous_lower)
        width = upper - lower if upper is not None and lower is not None else None
        self._highs.append(high)
        self._lows.append(low)
        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower
        return upper_cross, lower_cross, width

    def _cross(
        self,
        close: float,
        level: float | None,
        previous_level: float | None,
    ) -> bool:
        if self._previous_close is None or level is None or previous_level is None:
            return False
        return (
            close > level and self._previous_close <= previous_level
        ) or (
            close < level and self._previous_close >= previous_level
        )

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None


def exit_triggered(
    side: SignalSide,
    high: float,
    low: float,
    entry_price: float,
    box_width: float,
    profit_multiple: float,
    stop_multiple: float,
) -> bool:
    """Return whether the source stop or profit target was touched by the bar."""
    if side == 1:
        stop = entry_price - stop_multiple * box_width
        target = entry_price + profit_multiple * box_width
        return low <= stop or high >= target
    if side == -1:
        stop = entry_price + stop_multiple * box_width
        target = entry_price - profit_multiple * box_width
        return high >= stop or low <= target
    return False


def protection_prices(
    side: SignalSide,
    entry_price: float,
    box_width: float,
    profit_multiple: float,
    stop_multiple: float,
) -> tuple[float, float]:
    """Return (profit_price, stop_price) for the source position side."""
    if side == 1:
        return (
            entry_price + profit_multiple * box_width,
            entry_price - stop_multiple * box_width,
        )
    if side == -1:
        return (
            entry_price - profit_multiple * box_width,
            entry_price + stop_multiple * box_width,
        )
    raise ValueError("side must represent an open position")


class AdxIntelligentTrendTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 433545."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_smoothing_period: PositiveInt = 14
    adx_period: PositiveInt = 14
    adx_lower_level: float = 18.0
    box_lookback: PositiveInt = 20
    profit_target_multiple: PositiveFloat = 1.0
    stop_loss_multiple: PositiveFloat = 0.5
    enable_direction: int = 0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AdxIntelligentTrendTrackingStrategy(Strategy):
    """Five-minute ADX consolidation breakout strategy with box-based exits."""

    def __init__(self, config: AdxIntelligentTrendTrackingStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.adx = SourceAdx(config.adx_period, config.adx_smoothing_period)
        self.box = BreakoutBox(config.box_lookback)
        self._frozen_box_width: float | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        adx = self.adx.update(high, low, close)
        upper_cross, lower_cross, box_width = self.box.update(high, low, close)
        side = self._current_side()
        if side == 0:
            if not self._has_inflight_orders():
                self._frozen_box_width = None

        if not allow_orders or self._has_inflight_orders():
            return
        if side != 0 or adx is None or adx >= self.config.adx_lower_level:
            return
        target: SignalSide = 0
        if upper_cross and self.config.enable_direction in (-1, 0):
            target = 1
        elif lower_cross and self.config.enable_direction in (0, 1):
            target = -1
        if target == 0 or box_width is None or box_width <= 0.0:
            return
        self._frozen_box_width = box_width
        self._submit_entry(target, close)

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

    def _submit_entry(self, target: SignalSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx-intelligent-trend-tracking", error=exc, instrument_id=str(self.config.instrument_id))
            self._frozen_box_width = None
            return
        emit_order_sizing_approved(strategy_slug="adx-intelligent-trend-tracking", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_position_opened(self, event) -> None:
        """Submit source stop and target orders from the actual average entry price."""
        if (
            event.instrument_id != self.config.instrument_id
            or self.instrument is None
            or self._frozen_box_width is None
        ):
            return
        side: SignalSide = 1 if event.signed_qty > 0.0 else -1
        profit, stop = protection_prices(
            side,
            event.avg_px_open,
            self._frozen_box_width,
            float(self.config.profit_target_multiple),
            float(self.config.stop_loss_multiple),
        )
        exit_side = OrderSide.SELL if side == 1 else OrderSide.BUY
        profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.quantity,
            price=self.instrument.make_price(profit),
            reduce_only=True,
        )
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.quantity,
            trigger_price=self.instrument.make_price(stop),
            reduce_only=True,
        )
        self.submit_order(profit_order, position_id=event.position_id)
        self.submit_order(stop_order, position_id=event.position_id)

    def on_position_closed(self, event) -> None:
        """Cancel the unfilled sibling protection after either exit completes."""
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)
            self._frozen_box_width = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.adx.reset()
        self.box.reset()
        self._frozen_box_width = None
