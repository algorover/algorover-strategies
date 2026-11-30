from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "golden-cross-moving-average"


def is_trend_up(
    current_short: float,
    current_long: float,
    previous_short: float,
    previous_long: float,
    short_five_bars_ago: float,
    long_five_bars_ago: float,
) -> bool:
    """Return the exact Pine cross signal with its five-bar lookback filter."""
    crossed = (
        current_short > current_long and previous_short <= previous_long
    ) or (
        current_short < current_long and previous_short >= previous_long
    )
    return crossed and long_five_bars_ago > short_five_bars_ago


def should_close_long(close: float, medium_sma: float) -> bool:
    """Return whether the completed source bar closes the long position."""
    return close < medium_sma


class GoldenCrossMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the source three-SMA long-only strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 50
    medium_period: PositiveInt = 100
    long_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0025


class GoldenCrossMovingAverage(Strategy):
    """Preserve the completed one-hour bar behavior of FMZ strategy 440074.

    The limit entry at the signal-bar high is sized only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (resting entries count
    as reserved exposure); the source fixed 1 ETH maps to ``order_fraction`` at the
    benchmark-window median price. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage below the
    actual average entry price, then latches (cancel open orders including a resting
    entry, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: GoldenCrossMovingAverageConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.short_sma = SimpleMovingAverage(config.short_period)
        self.medium_sma = SimpleMovingAverage(config.medium_period)
        self.long_sma = SimpleMovingAverage(config.long_period)
        self.short_history: deque[float] = deque(maxlen=6)
        self.long_history: deque[float] = deque(maxlen=6)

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self._update_indicators(close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if not self._signal_history_ready():
            return

        if is_trend_up(
            self.short_history[-1],
            self.long_history[-1],
            self.short_history[-2],
            self.long_history[-2],
            self.short_history[0],
            self.long_history[0],
        ):
            if not is_long and not self._has_pending_orders():
                self._submit_limit_entry(bar.high.as_double())

        if is_long and should_close_long(close, self.medium_sma.value):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_indicators(self, close: float) -> None:
        """Update the SMAs and retain exactly the six values needed by Pine."""
        self.short_sma.update_raw(close)
        self.medium_sma.update_raw(close)
        self.long_sma.update_raw(close)
        if self.short_sma.initialized and self.long_sma.initialized:
            self.short_history.append(self.short_sma.value)
            self.long_history.append(self.long_sma.value)

    def _signal_history_ready(self) -> bool:
        return (
            self.medium_sma.initialized
            and len(self.short_history) == 6
            and len(self.long_history) == 6
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_limit_entry(self, high: float) -> None:
        """Submit Pine's long limit entry at the completed bar high."""
        assert self.instrument is not None
        try:
            price = self.instrument.make_price(high)
        except ValueError as exc:
            self.log.warning(f"Unable to create limit entry: {exc}")
            return
        quantity = self._qty(float(price))
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=price,
        )
        self.submit_order(order)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Check the loss exit from the actual average entry price (restart safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.short_sma.reset()
        self.medium_sma.reset()
        self.long_sma.reset()
        self.short_history.clear()
        self.long_history.clear()
        self._exit_pending = False
