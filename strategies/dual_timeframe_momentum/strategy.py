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
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-timeframe-momentum"
_NANOSECONDS_PER_HOUR = 3_600_000_000_000
_SUPPORTED_SOURCES = frozenset({"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"})


def _source_value(open_: float, high: float, low: float, close: float, source: str) -> float:
    """Return the selected Pine-compatible OHLC source value."""
    if source == "close":
        return close
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "open":
        return open_
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + close + close) / 4.0
    if source == "ohlc4":
        return (open_ + high + low + close) / 4.0
    raise ValueError(f"Unsupported source: {source}")


def _signal_state(
    values: list[float],
    ma_period: int,
    pivot_left: int,
    pivot_right: int,
) -> tuple[int, bool, bool]:
    """Return SMA slope direction and confirmed low/high pivot flags.

    The higher-timeframe value is intentionally sampled on every source bar,
    matching Pine calculations performed after ``request.security``.
    """
    trend = 0
    if len(values) >= ma_period + 1:
        previous_ma = sum(values[-ma_period - 1 : -1]) / ma_period
        current_ma = sum(values[-ma_period:]) / ma_period
        trend = 1 if current_ma > previous_ma else -1

    window_size = pivot_left + pivot_right + 1
    if len(values) < window_size:
        return trend, False, False
    window = values[-window_size:]
    candidate = window[pivot_left]
    return trend, candidate == min(window), candidate == max(window)


class DualTimeframeMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 20
    high_timeframe_hours: PositiveInt = 4
    pivot_left: PositiveInt = 5
    pivot_right: PositiveInt = 2
    source: str = "close"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.3


class DualTimeframeMomentum(Strategy):
    """Long-only dual-timeframe momentum strategy migrated from FMZ 449451.

    Confirmed four-hour source values are repeated across one-hour bars. A
    rising SMA plus a confirmed pivot low submits a long limit at the current
    bar open. A falling SMA plus a confirmed pivot high closes the long.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (current equity, gross position, reserved opening orders).
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar's low breaches the percentage below the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualTimeframeMomentumConfig) -> None:
        super().__init__(config)
        if config.source not in _SUPPORTED_SOURCES:
            raise ValueError(f"Unsupported source: {config.source}")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(
            int(config.ma_period) + 1,
            int(config.pivot_left) + int(config.pivot_right) + 1,
        )
        self._higher_values: deque[float] = deque(maxlen=history_size)
        self._confirmed_higher_value: float | None = None
        self._aggregate_open: float | None = None
        self._aggregate_high: float | None = None
        self._aggregate_low: float | None = None
        self._aggregate_close: float | None = None
        self._exit_pending = False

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trend, pivot_low, pivot_high = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        if pivot_low and trend == 1 and not is_long:
            self._enter_long(bar.open.as_double())
        elif pivot_high and trend == -1 and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_signal(self, bar: Bar) -> tuple[int, bool, bool]:
        interval_ns = int(self.config.high_timeframe_hours) * _NANOSECONDS_PER_HOUR
        timestamp_ns = int(bar.ts_event)
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._aggregate_open is None:
            self._aggregate_open = open_
            self._aggregate_high = high
            self._aggregate_low = low
        else:
            assert self._aggregate_high is not None
            assert self._aggregate_low is not None
            self._aggregate_high = max(self._aggregate_high, high)
            self._aggregate_low = min(self._aggregate_low, low)
        self._aggregate_close = close
        closes_higher_bar = timestamp_ns % interval_ns == 0 or (timestamp_ns + 1) % interval_ns == 0
        if closes_higher_bar:
            assert self._aggregate_open is not None
            assert self._aggregate_high is not None
            assert self._aggregate_low is not None
            assert self._aggregate_close is not None
            self._confirmed_higher_value = _source_value(
                self._aggregate_open,
                self._aggregate_high,
                self._aggregate_low,
                self._aggregate_close,
                self.config.source,
            )
            self._aggregate_open = None
            self._aggregate_high = None
            self._aggregate_low = None
            self._aggregate_close = None
        if self._confirmed_higher_value is None:
            return 0, False, False
        self._higher_values.append(self._confirmed_higher_value)
        return _signal_state(
            list(self._higher_values),
            int(self.config.ma_period),
            int(self.config.pivot_left),
            int(self.config.pivot_right),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, limit_price: float) -> None:
        quantity = self._quantity(limit_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                price=self.instrument.make_price(limit_price),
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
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
        self._exit_pending = False
        self._higher_values.clear()
        self._confirmed_higher_value = None
        self._aggregate_open = None
        self._aggregate_high = None
        self._aggregate_low = None
        self._aggregate_close = None
