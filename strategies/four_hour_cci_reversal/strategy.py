from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "four-hour-cci-reversal"


def cci(values: list[float] | tuple[float, ...]) -> float | None:
    """Return CCI using Pine ``cci(source, length)``; return zero for a constant window."""

    if not values:
        return None
    average = fmean(values)
    mean_deviation = fmean(abs(value - average) for value in values)
    if mean_deviation <= 1e-12:
        return 0.0
    return (values[-1] - average) / (0.015 * mean_deviation)


def crossed_above(previous: float | None, current: float, level: float) -> bool:
    """Match Pine crossover: prior value at or below, current value strictly above."""

    return previous is not None and previous <= level < current


def crossed_below(previous: float | None, current: float, level: float) -> bool:
    """Match Pine crossunder: prior value at or above, current value strictly below."""

    return previous is not None and previous >= level > current


class FourHourCciReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Backtestable FMZ 429145 parameters."""

    instrument_id: InstrumentId
    bar_type: BarType
    cci_length: PositiveInt = 11
    oversold: float = -150.0
    overbought: float = 150.0
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FourHourCciReversal(Strategy):
    """Faithful migration of the FMZ four-hour CCI reversal strategy.

    The source computes CCI separately on lows and highs: low CCI crossing above
    oversold goes long, while high CCI crossing below overbought goes short. Its
    15-minute KAMA never affects signals, so the unused calculation is omitted.
    Exits use the documented 1%/0.5% levels and bar extremes for trigger checks.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The stop-loss is measured from the actual average entry price
    (``avg_px_open``) on completed bars, so it is rebuilt after a restart; a hit (or a net
    position without a strategy position record) cancels open orders and latches
    reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip and
    stop-loss exit latch.
    """

    def __init__(self, config: FourHourCciReversalConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be lower than overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._highs: deque[float] = deque(maxlen=config.cci_length)
        self._lows: deque[float] = deque(maxlen=config.cci_length)
        self._previous_high_cci: float | None = None
        self._previous_low_cci: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            values = self._update_cci(data)
            if values is not None:
                # Preserve warm-up end values so the first live bar detects a fresh threshold cross.
                self._previous_high_cci, self._previous_low_cci = values

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        values = self._update_cci(bar)
        long_signal = short_signal = False
        if values is not None:
            high_cci, low_cci = values
            long_signal = crossed_above(self._previous_low_cci, low_cci, self.config.oversold)
            short_signal = crossed_below(self._previous_high_cci, high_cci, self.config.overbought)
            self._previous_high_cci = high_cci
            self._previous_low_cci = low_cci
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar, is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        # Advance indicators with in-flight orders to avoid stale multi-bar cross detection.
        if values is None or self._has_pending():
            return

        close = bar.close.as_double()
        if in_position:
            if self._take_profit_hit(bar, is_long) or (is_long and short_signal) or (is_short and long_signal):
                # FMZ flips on an opposite entry signal: close first, open once actually flat.
                if is_long and short_signal:
                    self._deferred_entry = (OrderSide.SELL, close)
                elif is_short and long_signal:
                    self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_signal:
            self._enter(OrderSide.BUY, close)
        elif short_signal:
            self._enter(OrderSide.SELL, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_cci(self, bar: Bar) -> tuple[float, float] | None:
        """Update high-low windows and return ``(high_cci, low_cci)`` or warm-up ``None``."""

        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        if len(self._highs) < self.config.cci_length:
            return None
        high_cci = cci(tuple(self._highs))
        low_cci = cci(tuple(self._lows))
        assert high_cci is not None and low_cci is not None
        return high_cci, low_cci

    def _stop_hit(self, bar: Bar, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""

        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        stop = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - stop)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + stop)

    def _take_profit_hit(self, bar: Bar, is_long: bool) -> bool:
        """Check the fixed-percentage take-profit from the average entry price."""

        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            return False
        take = float(self.config.take_profit_pct) / 100.0
        if is_long:
            return bar.high.as_double() >= entry * (1.0 + take)
        return bar.low.as_double() <= entry * (1.0 - take)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._previous_high_cci = None
        self._previous_low_cci = None
        self._exit_pending = False
        self._deferred_entry = None
