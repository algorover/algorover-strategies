from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderCanceled, OrderFilled, OrderRejected
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    """Pine-compatible Wilder moving average seeded by an arithmetic mean."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._seed: list[float] = []
        self.initialized = False

    def update(self, value: float) -> float | None:
        if not self.initialized:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            self.initialized = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._seed.clear()
        self.initialized = False


class _PineAdx:
    """ADX implementation matching the two independent Pine input lengths."""

    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._true_range = _WilderRma(di_length)
        self._plus_dm = _WilderRma(di_length)
        self._minus_dm = _WilderRma(di_length)
        self._adx = _WilderRma(adx_smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_high is None:
            self._previous_high = high
            self._previous_low = low
            self._previous_close = close
            return

        assert self._previous_low is not None
        assert self._previous_close is not None
        upward = high - self._previous_high
        downward = self._previous_low - low
        plus_dm = upward if upward > downward and upward > 0.0 else 0.0
        minus_dm = downward if downward > upward and downward > 0.0 else 0.0
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        smoothed_tr = self._true_range.update(true_range)
        smoothed_plus = self._plus_dm.update(plus_dm)
        smoothed_minus = self._minus_dm.update(minus_dm)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        if smoothed_tr is None or smoothed_plus is None or smoothed_minus is None:
            return

        plus_di = 0.0 if smoothed_tr == 0.0 else 100.0 * smoothed_plus / smoothed_tr
        minus_di = 0.0 if smoothed_tr == 0.0 else 100.0 * smoothed_minus / smoothed_tr
        denominator = plus_di + minus_di
        dx = abs(plus_di - minus_di) / (1.0 if denominator == 0.0 else denominator)
        smoothed_adx = self._adx.update(dx)
        if smoothed_adx is not None:
            self.value = 100.0 * smoothed_adx
            self.initialized = True

    def reset(self) -> None:
        self._true_range.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.value = 0.0
        self.initialized = False


def _breakout_cross(closes: list[float], lookback: int) -> int:
    """Return 1 for an upward zero cross, -1 for downward, or 0 otherwise."""

    required = lookback + 2
    if len(closes) < required:
        return 0
    current_difference = closes[-1] - closes[-1 - lookback]
    previous_difference = closes[-2] - closes[-2 - lookback]
    if current_difference > 0.0 and previous_difference < 0.0:
        return 1
    if current_difference < 0.0 and previous_difference > 0.0:
        return -1
    return 0


def _exit_prices(
    entry_price: float,
    tick_size: float,
    entry_side: OrderSide,
    take_profit_ticks: int,
    stop_loss_ticks: int,
) -> tuple[float, float]:
    """Return take-profit and stop prices for a filled entry."""

    direction = 1.0 if entry_side == OrderSide.BUY else -1.0
    take_profit = entry_price + direction * take_profit_ticks * tick_size
    stop_loss = entry_price - direction * stop_loss_ticks * tick_size
    return take_profit, stop_loss


class CrudeOilAdxTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 10.0
    breakout_lookback: PositiveInt = 65
    take_profit_ticks: PositiveInt = 450
    stop_loss_ticks: PositiveInt = 300
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.21
    warmup_days: PositiveInt = 4


class CrudeOilAdxTrendFollowing(Strategy):
    """Trade zero crosses of the 65-bar close difference when ADX exceeds 10.

    This ports FMZ strategy 439983 on one-hour bars. Opposite signals reverse
    the position. Each filled entry receives a 450-tick profit order and a
    300-tick stop order, preserving Pine's tick-based exit distances.
    """

    def __init__(self, config: CrudeOilAdxTrendFollowingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._adx = _PineAdx(int(config.di_length), int(config.adx_smoothing))
        self._closes: deque[float] = deque(maxlen=int(config.breakout_lookback) + 2)
        self._halt_entries = False
        self._entry_order_ids: set[ClientOrderId] = set()
        self._exit_order_ids: set[ClientOrderId] = set()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        if self._halt_entries or signal == 0 or not self._adx.initialized or self._entry_order_ids:
            return
        if self._adx.value <= float(self.config.adx_threshold):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal > 0 and not is_long:
            self._cancel_exits()
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signal < 0 and not is_short:
            self._cancel_exits()
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> int:
        close = bar.close.as_double()
        self._adx.update(bar.high.as_double(), bar.low.as_double(), close)
        self._closes.append(close)
        return _breakout_cross(list(self._closes), int(self.config.breakout_lookback))

    def _enter(self, side: OrderSide, price: float) -> None:
        if self._halt_entries or self._entry_order_ids:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        )
        self._entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def _qty(self, price: float):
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
                strategy_slug="crude-oil-adx-trend-following", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="crude-oil-adx-trend-following", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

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
        assert self.instrument is not None
        entry_price = event.last_px.as_double()
        tick_size = self.instrument.price_increment.as_double()
        exit_side = OrderSide.SELL if event.order_side == OrderSide.BUY else OrderSide.BUY
        take_profit, stop_loss = _exit_prices(
            entry_price,
            tick_size,
            event.order_side,
            int(self.config.take_profit_ticks),
            int(self.config.stop_loss_ticks),
        )

        try:
            take_profit_order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=event.last_qty,
                price=self.instrument.make_price(take_profit),
                post_only=False,
                reduce_only=True,
            )
            stop_order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=event.last_qty,
                trigger_price=self.instrument.make_price(stop_loss),
                reduce_only=True,
            )
        except ValueError:
            self._emergency_close()
            return
        self._exit_order_ids.update(
            {take_profit_order.client_order_id, stop_order.client_order_id},
        )
        self.submit_order(take_profit_order)
        if not self._halt_entries:
            self.submit_order(stop_order)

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._halt_entries = False
        self._adx.reset()
        self._closes.clear()
        self._entry_order_ids.clear()
        self._exit_order_ids.clear()
