from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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


PriceSource = Literal["close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"]
BarAction = Literal["enter", "close", "none"]


def _percent_r(
    highs: list[float],
    lows: list[float],
    sources: list[float],
    length: int,
) -> float | None:
    """Return Pine-compatible Percent R once the complete window is available."""
    if length <= 0:
        raise ValueError("length must be positive")
    if len(highs) < length or len(lows) < length or len(sources) < length:
        return None
    highest = max(highs[-length:])
    lowest = min(lows[-length:])
    spread = highest - lowest
    if spread == 0.0:
        return None
    return 100.0 * (sources[-1] - highest) / spread


def _should_enter_long(percent_r: float | None, low_marker: int, high_marker: int) -> bool:
    """Match the strict FMZ entry interval without adding boundary signals."""
    return percent_r is not None and low_marker < percent_r < high_marker


def _bar_action(is_long: bool, is_non_flat: bool, has_signal: bool) -> BarAction:
    """Resolve the FMZ order sequence without same-callback re-entry."""
    if is_long:
        return "close" if is_non_flat else "none"
    return "enter" if has_signal else "none"


def _bar_source(bar: Bar, source: PriceSource) -> float:
    open_ = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    if source == "open":
        return open_
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + 2.0 * close) / 4.0
    if source == "ohlc4":
        return (open_ + high + low + close) / 4.0
    return close


class DailyPercentRReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    low_marker: int = -87
    high_marker: int = -20
    length: PositiveInt = 3
    source: PriceSource = "close"
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.11
    warmup_days: PositiveInt = 1


class DailyPercentRReversal(Strategy):
    """Long the neutral Percent R zone and close after one complete bar.

    The FMZ strategy submits a close instruction on every non-flat candle. With
    next-bar market fills, a new long survives its signal bar and is closed on
    the following calculation, reproducing a one-complete-bar holding period.
    The daily security values and computed equity order size in the source are
    unused, so neither affects this port.
    """

    def __init__(self, config: DailyPercentRReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.low_marker >= config.high_marker:
            raise ValueError("low_marker must be less than high_marker")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.length))
        self._lows: deque[float] = deque(maxlen=int(config.length))
        self._sources: deque[float] = deque(maxlen=int(config.length))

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
            self._update_window(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        percent_r = self._update_window(bar)
        if self._has_pending():
            return

        action = _bar_action(
            is_long=self.portfolio.is_net_long(self.config.instrument_id),
            is_non_flat=bar.low.as_double() < bar.high.as_double(),
            has_signal=_should_enter_long(percent_r, self.config.low_marker, self.config.high_marker),
        )
        if action == "close":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "enter":
            self._enter_long(bar.close.as_double())

    def _update_window(self, bar: Bar) -> float | None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._sources.append(_bar_source(bar, self.config.source))
        return _percent_r(
            list(self._highs),
            list(self._lows),
            list(self._sources),
            int(self.config.length),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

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
                strategy_slug="daily-percent-r-reversal", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-percent-r-reversal", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._sources.clear()
