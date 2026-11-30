from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "relative-strength-strategy-based-on-price"


@dataclass(frozen=True)
class SignalState:
    long_entry: bool
    short_entry: bool
    moving_average: float
    stop_distance: float


class RelativeStrengthStrategyBasedOnPriceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 100
    stop_range_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class RelativeStrengthStrategyBasedOnPrice(Strategy):
    """Price relative-strength breakout with range-based position exits.

    This is a bar-based port of FMZ strategy 129078. It preserves the source
    one-hour bars, inclusive highest/lowest breakout tests, bidirectional
    reversal signals, and the two source exit families. The favorable extreme
    exit becomes active only after price has moved one stop distance from the
    entry and then crosses to the opposite side of the moving average.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). After a restart with no local entry price,
    the hard stop is rebuilt from the actual ``avg_px_open``; a net position without a
    strategy position record is closed. Hard-stop and strength exits latch (cancel open
    orders, keep closing reduce-only) until actually flat with nothing pending. An
    opposite signal still only closes the position; entry needs a later signal.
    """

    def __init__(self, config: RelativeStrengthStrategyBasedOnPriceConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_range_multiplier < 0.1:
            raise ValueError("stop_range_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[tuple[float, float, float, float, float]] = deque(
            maxlen=int(config.lookback),
        )
        self._entry_price = 0.0
        self._favorable_extreme = 0.0
        self._exit_pending = False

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
        state = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Restart: rebuild the entry reference from the actual fill, or close unprotected.
        unprotected = (
            in_position
            and not self._exit_pending
            and self._entry_price <= 0.0
            and not self._rebuild_entry()
        )
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long:
            self._favorable_extreme = max(self._favorable_extreme, high)
            hard_stop = close < self._entry_price - state.stop_distance
            strength_exit = (
                close < state.moving_average
                and self._favorable_extreme > self._entry_price + state.stop_distance
            )
            if hard_stop or strength_exit:
                self._entry_price = self._favorable_extreme = 0.0
                self._latch_exit(True)
                return
        elif is_short:
            self._favorable_extreme = min(self._favorable_extreme, low)
            hard_stop = close > self._entry_price + state.stop_distance
            strength_exit = (
                close > state.moving_average
                and self._favorable_extreme < self._entry_price - state.stop_distance
            )
            if hard_stop or strength_exit:
                self._entry_price = self._favorable_extreme = 0.0
                self._latch_exit(True)
                return

        if state.long_entry and not is_long:
            if is_short:
                self._close_all()
                return
            self._enter(OrderSide.BUY, close)
        elif state.short_entry and not is_short:
            if is_long:
                self._close_all()
                return
            self._enter(OrderSide.SELL, close)

    def _rebuild_entry(self) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        self._favorable_extreme = entry
        return True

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

    def _advance(self, bar: Bar) -> SignalState | None:
        values = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        self._bars.append(values)
        if len(self._bars) < int(self.config.lookback):
            return None
        return self._signal_from_window(
            tuple(self._bars),
            stop_range_multiplier=float(self.config.stop_range_multiplier),
        )

    @staticmethod
    def _signal_from_window(
        bars: tuple[tuple[float, float, float, float, float], ...],
        *,
        stop_range_multiplier: float,
    ) -> SignalState:
        """Return signals from OHLCV tuples ordered from oldest to newest."""
        close = bars[-1][3]
        moving_average = sum(item[3] for item in bars) / len(bars)
        weighted_range = sum((item[1] - item[2]) * item[4] for item in bars)
        upper_pressure = sum((item[1] - item[3]) * item[4] for item in bars)
        lower_pressure = sum((item[3] - item[2]) * item[4] for item in bars)
        absolute_body = sum(abs(item[3] - item[0]) * item[4] for item in bars)
        down_body = sum(max(item[0] - item[3], 0.0) * item[4] for item in bars)
        up_body = sum(max(item[3] - item[0], 0.0) * item[4] for item in bars)

        short_range_strength = weighted_range > 0.0 and upper_pressure / weighted_range > 0.5
        long_range_strength = weighted_range > 0.0 and lower_pressure / weighted_range > 0.5
        short_body_strength = absolute_body > 0.0 and down_body / absolute_body > 0.5
        long_body_strength = absolute_body > 0.0 and up_body / absolute_body > 0.5
        highest = max(item[1] for item in bars)
        lowest = min(item[2] for item in bars)
        average_range = sum(item[1] - item[2] for item in bars) / len(bars)

        return SignalState(
            long_entry=(
                long_range_strength
                and long_body_strength
                and close > moving_average
                and bars[-1][1] >= highest
            ),
            short_entry=(
                short_range_strength
                and short_body_strength
                and close < moving_average
                and bars[-1][2] <= lowest
            ),
            moving_average=moving_average,
            stop_distance=stop_range_multiplier * average_range,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self._entry_price = price
        self._favorable_extreme = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _close_all(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self._favorable_extreme = 0.0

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
        self._bars.clear()
        self._entry_price = 0.0
        self._favorable_extreme = 0.0
        self._exit_pending = False
