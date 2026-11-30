from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "reversal-bollinger-bands-strategy"

def population_stdev(values: list[float]) -> float:
    """Return the population standard deviation used by Pine Script stdev."""
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5


def bollinger_bands(
    closes: list[float],
    period: int,
    deviation: float,
) -> tuple[float, float, float] | None:
    """Return basis, upper, and lower bands for the trailing close window."""
    if len(closes) < period:
        return None
    window = closes[-period:]
    basis = sum(window) / period
    width = population_stdev(window) * deviation
    return basis, basis + width, basis - width


def reversal_signal(
    previous_open: float,
    previous_close: float,
    previous_lower: float,
    previous_upper: float,
    current_upper: float,
) -> int:
    """Return 1 for long, -1 for short, or 0 using the exact source indexing."""
    if previous_open < previous_lower and previous_close < previous_lower:
        return 1
    if previous_open > previous_upper and previous_close > current_upper:
        return -1
    return 0


def bracket_levels(
    highs: list[float],
    lows: list[float],
    lookback: int,
    side: int,
) -> tuple[float, float]:
    """Return stop and take-profit prices from the current trailing window."""
    recent_high = max(highs[-lookback:])
    recent_low = min(lows[-lookback:])
    if side > 0:
        return recent_low, recent_high
    return recent_high, recent_low


class ReversalBollingerBandsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bollinger_period: PositiveInt = 20
    bollinger_stddev: PositiveFloat = 2.0
    exit_lookback: PositiveInt = 10
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class ReversalBollingerBandsStrategy(Strategy):
    """Trade reversals after the source strategy's Bollinger band breaches.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the source fixed trade size). A reversal
    closes the open position reduce-only first; the new side is deferred to
    ``on_position_closed`` and opens only once flat with no pending orders. The source
    recent-range stop/take-profit trigger a reduce-only close that latches (cancel open
    orders, keep closing) until flat; a position without recorded levels (e.g. after a
    restart) is closed the same way because the window levels are tied to the signal.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, flat/pending-guarded
    reversal, missing-level protection and exit latch.
    """

    def __init__(self, config: ReversalBollingerBandsStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(int(config.bollinger_period), int(config.exit_lookback)) + 1
        self._closes: deque[float] = deque(maxlen=history_size)
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._pending_entry: tuple[int, float, float, float] | None = None
        self._exit_pending = False
        self._stopping = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_history(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        current_bands = self._append_bar(bar)
        if current_bands is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exiting = False
        if self._exit_pending:
            exiting = self._latch_exit(in_position)
        elif in_position and self._exit_triggered(bar, is_long, is_short):
            self._clear_levels()
            exiting = self._latch_exit(in_position)
        if exiting:
            self._remember_bar(bar, current_bands)
            return

        signal = self._current_signal(current_bands)
        if signal and not self._has_pending():
            stop_price, take_profit_price = bracket_levels(
                list(self._highs),
                list(self._lows),
                int(self.config.exit_lookback),
                signal,
            )
            if (signal > 0 and is_long) or (signal < 0 and is_short):
                self._stop_price = stop_price
                self._take_profit_price = take_profit_price
            elif is_long or is_short:
                # Close first; the new side opens only once flat (see on_position_closed).
                self._close_position()
                self._pending_entry = (signal, stop_price, take_profit_price, bar.close.as_double())
            else:
                self._open_position(signal, stop_price, take_profit_price, bar.close.as_double())

        self._remember_bar(bar, current_bands)

    def on_position_closed(self, event) -> None:
        """Submit a deferred reversal only after the prior position is flat."""
        if self._stopping or self._pending_entry is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        entry = self._pending_entry
        self._pending_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open_position(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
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

    def _append_bar(self, bar: Bar) -> tuple[float, float, float] | None:
        self._closes.append(bar.close.as_double())
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        return bollinger_bands(
            list(self._closes),
            int(self.config.bollinger_period),
            float(self.config.bollinger_stddev),
        )

    def _update_history(self, bar: Bar) -> None:
        bands = self._append_bar(bar)
        if bands is not None:
            self._remember_bar(bar, bands)

    def _remember_bar(self, bar: Bar, bands: tuple[float, float, float]) -> None:
        _, upper, lower = bands
        self._previous_open = bar.open.as_double()
        self._previous_close = bar.close.as_double()
        self._previous_upper = upper
        self._previous_lower = lower

    def _current_signal(self, bands: tuple[float, float, float]) -> int:
        if (
            self._previous_open is None
            or self._previous_close is None
            or self._previous_upper is None
            or self._previous_lower is None
        ):
            return 0
        _, current_upper, _ = bands
        return reversal_signal(
            self._previous_open,
            self._previous_close,
            self._previous_lower,
            self._previous_upper,
            current_upper,
        )

    def _exit_triggered(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        if self._stop_price is None or self._take_profit_price is None:
            # Position without recorded levels (e.g. restart): exit, never hold unprotected.
            return is_long or is_short
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        if is_short:
            return high >= self._stop_price or low <= self._take_profit_price
        return False

    def _open_position(
        self, signal: int, stop_price: float, take_profit_price: float, price: float,
    ) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._stop_price = stop_price
        self._take_profit_price = take_profit_price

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

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_levels()

    def _clear_levels(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._stopping = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._previous_open = None
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._stop_price = None
        self._take_profit_price = None
        self._pending_entry = None
        self._exit_pending = False
        self._stopping = False
