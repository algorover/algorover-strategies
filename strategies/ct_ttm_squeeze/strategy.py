from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _linreg_endpoint(values: Sequence[float]) -> float:
    """Return the endpoint of an ordinary least-squares line over the values."""
    count = len(values)
    if count == 1:
        return values[0]
    sum_x = count * (count - 1) / 2.0
    sum_x2 = count * (count - 1) * (2 * count - 1) / 6.0
    sum_y = sum(values)
    sum_xy = sum(index * value for index, value in enumerate(values))
    denominator = count * sum_x2 - sum_x * sum_x
    slope = (count * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / count
    return intercept + slope * (count - 1)


def _signal_from_oscillator(oscillator: float | None) -> tuple[bool, bool]:
    """Map the oscillator sign to the source strategy's long and short states."""
    if oscillator is None:
        return False, False
    return oscillator > 0.0, oscillator < 0.0


class CtTtmSqueezeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.63
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 40


class CtTtmSqueeze(Strategy):
    """Trade the sign of the CT TTM linear-regression oscillator.

    This is a bar-based port of FMZ strategy 432215. The PineScript uses daily
    bars and reverses between long and short whenever the oscillator changes
    sign. Its executable source contains no stop-loss or take-profit orders.
    """

    def __init__(self, config: CtTtmSqueezeConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds the exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self._detrended: deque[float] = deque(maxlen=length)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = _signal_from_oscillator(self._advance(bar))
        if self._holding_limit_reached():
            return
        if self._has_pending() or (not long_signal and not short_signal):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> float | None:
        """Update source-equivalent rolling windows and return the oscillator."""
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(bar.close.as_double())
        length = int(self.config.length)
        if len(self._closes) < length:
            return None

        midpoint_sum = (max(self._highs) + min(self._lows)) / 2.0 + sum(self._closes) / length
        self._detrended.append(self._closes[-1] - midpoint_sum / 2.0)
        if len(self._detrended) < length:
            return None
        return _linreg_endpoint(tuple(self._detrended))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
                strategy_slug="ct-ttm-squeeze", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="ct-ttm-squeeze", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._detrended.clear()
