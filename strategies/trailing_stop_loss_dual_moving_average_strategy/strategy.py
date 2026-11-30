from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "trailing-stop-loss-dual-moving-average-strategy"


def crossed_above(
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
) -> bool:
    """Return Pine-compatible crossover state for two completed-bar values."""
    return (
        previous_fast is not None
        and previous_slow is not None
        and fast > slow
        and previous_fast <= previous_slow
    )


def crossed_below(
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
) -> bool:
    """Return Pine-compatible crossunder state for two completed-bar values."""
    return (
        previous_fast is not None
        and previous_slow is not None
        and fast < slow
        and previous_fast >= previous_slow
    )


def initial_trailing_price(close: float, deviation_percent: float) -> float:
    """Initialize the source trailing price on the bearish crossover bar."""
    return close * (1.0 - deviation_percent / 100.0)


def advance_trailing_price(
    previous_price: float,
    high: float,
    deviation_percent: float,
) -> float:
    """Move the trailing price upward using the current completed bar high."""
    candidate = high * (1.0 - deviation_percent / 100.0)
    return max(candidate, previous_price)


def crossed_below_trailing_price(
    previous_source: float,
    previous_price: float,
    source: float,
    price: float,
) -> bool:
    """Apply Pine crossunder semantics to the selected exit source and trail."""
    return source < price and previous_source >= previous_price


class _SimpleMovingAverage:
    """Compute an exact rolling arithmetic mean without indicator API ambiguity."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value
        self.value = self.total / self.period if self.initialized else None

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0
        self.value = None


class TrailingStopLossDualMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only dual-SMA trailing-stop strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 21
    slow_period: PositiveInt = 49
    enable_trailing: bool = True
    trailing_deviation_percent: PositiveFloat = 3.0
    warmup_days: PositiveInt = 49
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186057
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0023


class TrailingStopLossDualMovingAverage(Strategy):
    """Preserve the completed daily-bar behavior of FMZ strategy 437040.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source fixed
    ``quantity`` 1 ETH maps to ``order_fraction`` 0.00186057 of ``initial_capital`` 100000 at
    the original venue leverage 10 (median ETHUSDT daily close 1860.57 over
    2026-05-22..2026-08-20). The trailing exit only arms after a bearish cross, so an added
    loss exit (not in the source) closes on a completed-bar breach of ``stop_loss_pct``
    from the actual average fill (``avg_px_open``): it cancels open orders and closes
    reduce-only through a persistent latch until flat with nothing pending; a position
    without a strategy record is closed the same way.
    """

    def __init__(self, config: TrailingStopLossDualMovingAverageConfig) -> None:
        if config.fast_period >= config.slow_period:
            raise ValueError("SMA periods must satisfy fast_period < slow_period")
        if config.trailing_deviation_percent > 100.0:
            raise ValueError("trailing_deviation_percent must not exceed 100")
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.fast_sma = _SimpleMovingAverage(config.fast_period)
        self.slow_sma = _SimpleMovingAverage(config.slow_period)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.trailing_price: float | None = None
        self.previous_exit_source: float | None = None
        self.previous_exit_price: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_averages(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_averages(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (
            is_long and self._loss_hit(bar.high.as_double(), bar.low.as_double(), is_long=True)
        ):
            self._reset_trailing_state()
            if self._latch_exit(is_long):
                return
        if self.fast_sma.value is None or self.slow_sma.value is None:
            return

        bullish_cross = crossed_above(
            self.previous_fast,
            self.previous_slow,
            self.fast_sma.value,
            self.slow_sma.value,
        )
        bearish_cross = crossed_below(
            self.previous_fast,
            self.previous_slow,
            self.fast_sma.value,
            self.slow_sma.value,
        )
        self.previous_fast = self.fast_sma.value
        self.previous_slow = self.slow_sma.value

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if bullish_cross:
            self._reset_trailing_state()
            if not is_long and not self._has_pending():
                self._submit_entry(bar.close.as_double())
            return

        if not is_long:
            self._reset_trailing_state()
            return

        if bearish_cross:
            if not self.config.enable_trailing:
                self._close_position()
                return
            self.trailing_price = initial_trailing_price(
                bar.close.as_double(),
                self.config.trailing_deviation_percent,
            )
            self.previous_exit_source = bar.close.as_double()
            self.previous_exit_price = self.trailing_price
            return

        if self.trailing_price is None:
            return

        next_price = advance_trailing_price(
            self.trailing_price,
            bar.high.as_double(),
            self.config.trailing_deviation_percent,
        )
        source = bar.low.as_double()
        assert self.previous_exit_source is not None
        assert self.previous_exit_price is not None
        should_close = crossed_below_trailing_price(
            self.previous_exit_source,
            self.previous_exit_price,
            source,
            next_price,
        )
        self.trailing_price = next_price
        self.previous_exit_source = source
        self.previous_exit_price = next_price
        if should_close:
            self._close_position()
            self._reset_trailing_state()

    def _update_averages(self, close: float) -> None:
        """Update both rolling means while retaining completed prior values."""
        if self.fast_sma.value is not None and self.slow_sma.value is not None:
            self.previous_fast = self.fast_sma.value
            self.previous_slow = self.slow_sma.value
        self.fast_sma.update(close)
        self.slow_sma.update(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _reset_trailing_state(self) -> None:
        self.trailing_price = None
        self.previous_exit_source = None
        self.previous_exit_price = None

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.fast_sma.reset()
        self.slow_sma.reset()
        self.previous_fast = None
        self.previous_slow = None
        self._reset_trailing_state()
