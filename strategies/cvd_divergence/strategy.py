from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled, OrderCanceled, OrderRejected
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class CvdSample:
    """Store the oscillator and price fields used by one pivot candidate."""

    cvd: float
    low: float
    high: float


def pine_volume_delta(
    previous_close: float,
    open_price: float,
    high: float,
    low: float,
    close: float,
    volume: float,
) -> float:
    """Return the source Bull/Bear Balance volume delta for one complete bar."""

    iff_1 = max(high - previous_close, close - low) if previous_close < open_price else max(high - open_price, close - low)
    iff_2 = high - low if previous_close > open_price else max(open_price - previous_close, high - low)
    iff_3 = max(high - previous_close, close - low) if previous_close < open_price else high - open_price
    iff_4 = high - low if previous_close > open_price else max(open_price - previous_close, high - low)
    iff_5 = max(open_price - previous_close, high - low) if previous_close < open_price else high - low
    iff_6 = max(high - open_price, close - low) if previous_close > open_price else iff_5
    iff_7 = iff_4 if high - close < close - low else iff_6
    iff_8 = iff_3 if high - close > close - low else iff_7
    iff_9 = iff_2 if close > open_price else iff_8
    bull_power = iff_1 if close < open_price else iff_9

    iff_10 = max(previous_close - open_price, high - low) if previous_close > open_price else high - low
    iff_11 = max(previous_close - low, high - close) if previous_close > open_price else max(open_price - low, high - close)
    iff_12 = max(previous_close - open_price, high - low) if previous_close > open_price else high - low
    iff_13 = max(previous_close - low, high - close) if previous_close > open_price else open_price - low
    iff_14 = max(open_price - low, high - close) if previous_close < open_price else high - low
    iff_15 = max(previous_close - open_price, high - low) if previous_close > open_price else iff_14
    iff_16 = iff_13 if high - close < close - low else iff_15
    iff_17 = iff_12 if high - close > close - low else iff_16
    iff_18 = iff_11 if close > open_price else iff_17
    bear_power = iff_10 if close < open_price else iff_18

    total_power = bull_power + bear_power
    if total_power <= 1e-12:
        return 0.0
    return (bull_power - bear_power) / total_power * volume


class CvdDivergenceSignalEngine:
    """Incrementally reproduce confirmed Pine CVD pivot divergences.

    ``update`` returns ``(long_signal, short_signal)`` on the bar where the
    right-side pivot window confirms a candidate. Pivot history is separated by
    direction because Pine ``valuewhen`` tracks low and high events separately.
    """

    def __init__(self, pivot_left: int, pivot_right: int, range_min: int, range_max: int) -> None:
        self.pivot_left = pivot_left
        self.pivot_right = pivot_right
        self.range_min = range_min
        self.range_max = range_max
        self._previous_close: float | None = None
        self._cvd = 0.0
        self._bar_index = -1
        self._samples: deque[CvdSample] = deque(maxlen=pivot_left + pivot_right + 1)
        self._previous_low_pivot: tuple[int, CvdSample] | None = None
        self._previous_high_pivot: tuple[int, CvdSample] | None = None

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[bool, bool]:
        """Consume one bar and return confirmed ``(long, short)`` signals."""

        self._bar_index += 1
        if self._previous_close is not None:
            self._cvd += pine_volume_delta(
                self._previous_close,
                open_price,
                high,
                low,
                close,
                volume,
            )
        self._previous_close = close
        self._samples.append(CvdSample(cvd=self._cvd, low=low, high=high))
        if len(self._samples) < self._samples.maxlen:
            return False, False

        samples = tuple(self._samples)
        candidate = samples[self.pivot_left]
        is_pivot_low = all(candidate.cvd <= sample.cvd for index, sample in enumerate(samples) if index != self.pivot_left)
        is_pivot_high = all(candidate.cvd >= sample.cvd for index, sample in enumerate(samples) if index != self.pivot_left)
        long_signal = self._low_divergence(candidate) if is_pivot_low else False
        short_signal = self._high_divergence(candidate) if is_pivot_high else False
        return long_signal, short_signal

    def _in_range(self, previous_detection_index: int) -> bool:
        """Match ``barssince(previous_pivot[1])`` from the Pine source."""

        bars_since_shifted_event = self._bar_index - previous_detection_index - 1
        return self.range_min <= bars_since_shifted_event <= self.range_max

    def _low_divergence(self, candidate: CvdSample) -> bool:
        previous = self._previous_low_pivot
        self._previous_low_pivot = (self._bar_index, candidate)
        if previous is None or not self._in_range(previous[0]):
            return False
        prior = previous[1]
        regular_bullish = candidate.low < prior.low and candidate.cvd > prior.cvd
        hidden_bullish = candidate.low > prior.low and candidate.cvd < prior.cvd
        return regular_bullish or hidden_bullish

    def _high_divergence(self, candidate: CvdSample) -> bool:
        previous = self._previous_high_pivot
        self._previous_high_pivot = (self._bar_index, candidate)
        if previous is None or not self._in_range(previous[0]):
            return False
        prior = previous[1]
        regular_bearish = candidate.high > prior.high and candidate.cvd < prior.cvd
        hidden_bearish = candidate.high < prior.high and candidate.cvd > prior.cvd
        return regular_bearish or hidden_bearish

    def reset(self) -> None:
        """Clear cumulative CVD, pivot windows, and prior pivot events."""

        self._previous_close = None
        self._cvd = 0.0
        self._bar_index = -1
        self._samples.clear()
        self._previous_low_pivot = None
        self._previous_high_pivot = None


class CvdDivergenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric FMZ 444980 strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 20
    pivot_right: PositiveInt = 3
    pivot_left: PositiveInt = 7
    range_max: PositiveInt = 60
    range_min: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.11
    warmup_days: PositiveInt = 70


class CvdDivergence(Strategy):
    """Trade confirmed CVD divergences with fixed-percent protective exits."""

    def __init__(self, config: CvdDivergenceConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100 or not config.take_profit_pct < 100:
            raise ValueError("protective percentages must define positive prices and a stop of at least 0.1")
        if config.range_min > config.range_max:
            raise ValueError("range_min must not exceed range_max")
        self.instrument: Instrument | None = None
        self._signals = CvdDivergenceSignalEngine(
            pivot_left=config.pivot_left,
            pivot_right=config.pivot_right,
            range_min=config.range_min,
            range_max=config.range_max,
        )
        self._halt_entries = False
        self._entry_order_ids: set[ClientOrderId] = set()
        self._exit_order_ids: set[ClientOrderId] = set()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: object) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._update_signals(bar)
        if self._halt_entries or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long:
            if short_signal:
                self._reverse(OrderSide.SELL, bar.close.as_double())
            return
        if is_short:
            if long_signal:
                self._reverse(OrderSide.BUY, bar.close.as_double())
            return
        if long_signal:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_signal:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_signals(self, bar: Bar) -> tuple[bool, bool]:
        """Convert a Nautilus bar into the source OHLCV signal inputs."""

        return self._signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending(self) -> bool:
        """Ignore resting protective exits when checking entry workflow orders."""

        orders = (
            *self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
            *self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id),
        )
        return any(order.client_order_id not in self._exit_order_ids for order in orders)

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
                strategy_slug="cvd-divergence", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cvd-divergence", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _enter(self, side: OrderSide, price: float) -> None:
        if self._halt_entries or self._has_pending():
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Cancel protective orders, flatten, then submit the opposite entry."""

        self._exit_order_ids.clear()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(side, price)

    def _emergency_close(self) -> None:
        """Fail closed after incomplete/failed protection; Runtime owns recovery."""
        self._halt_entries = True
        self._exit_order_ids.clear()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_order_filled(self, event: OrderFilled) -> None:
        entry_fill = event.client_order_id in self._entry_order_ids
        exit_fill = event.client_order_id in self._exit_order_ids
        if not entry_fill and not exit_fill:
            return
        order = self.cache.order(event.client_order_id)
        if self._halt_entries or order is None or not order.is_closed:
            # Do not carry a partially protected remainder or retry an opening.
            self._emergency_close()
            return
        if entry_fill:
            self._entry_order_ids.discard(event.client_order_id)
            self._place_exits(event)
        else:
            self._exit_order_ids.discard(event.client_order_id)
            self._cancel_exits()

    def _place_exits(self, event: OrderFilled) -> None:
        """Submit paired stop and limit exits derived from the actual fill price."""

        assert self.instrument is not None
        entry_side, entry_price, quantity = event.order_side, event.last_px.as_double(), event.last_qty
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        take_fraction = float(self.config.take_profit_pct) / 100.0
        if entry_side == OrderSide.BUY:
            exit_side = OrderSide.SELL
            stop_value = entry_price * (1.0 - stop_fraction)
            take_value = entry_price * (1.0 + take_fraction)
        else:
            exit_side = OrderSide.BUY
            stop_value = entry_price * (1.0 + stop_fraction)
            take_value = entry_price * (1.0 - take_fraction)
        try:
            stop_order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(stop_value),
                reduce_only=True,
            )
            take_order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                price=self.instrument.make_price(take_value),
                reduce_only=True,
            )
        except ValueError:
            self._emergency_close()
            return
        self._exit_order_ids.update({stop_order.client_order_id, take_order.client_order_id})
        self.submit_order(stop_order)
        if not self._halt_entries:
            self.submit_order(take_order)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        lost_protection = event.client_order_id in self._exit_order_ids
        if not self._halt_entries:
            self._entry_order_ids.discard(event.client_order_id)
        self._exit_order_ids.discard(event.client_order_id)
        if lost_protection:
            self._emergency_close()

    def on_order_rejected(self, event: OrderRejected) -> None:
        if event.client_order_id in self._entry_order_ids or event.client_order_id in self._exit_order_ids:
            self._emergency_close()
        self._entry_order_ids.discard(event.client_order_id)

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def _cancel_exits(self) -> None:
        if self._exit_order_ids:
            self._exit_order_ids.clear()
            self.cancel_all_orders(self.config.instrument_id)

    def on_stop(self) -> None:
        self._halt_entries = True
        self._exit_order_ids.clear()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._halt_entries = False
        self._entry_order_ids.clear()
        self._exit_order_ids.clear()
