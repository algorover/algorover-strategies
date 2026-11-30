from __future__ import annotations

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


STRATEGY_SLUG = "sma-crossover-take-profit"


def crossed_above(
    previous_short: float,
    previous_long: float,
    current_short: float,
    current_long: float,
) -> bool:
    """Return whether the short average crossed strictly above the long average."""
    return previous_short <= previous_long and current_short > current_long


class SmaCrossoverTakeProfitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only SMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 10
    long_period: PositiveInt = 30
    take_profit_offset: PositiveFloat = 6.0
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00223


class SmaCrossoverTakeProfit(Strategy):
    """Preserve the executable bar behavior of FMZ strategy 452821.

    Strategy Refactor V3 (2026-09-26): the source fixed 1 ETH order is mapped to
    ``leverage x order_fraction`` of initial capital at the original venue leverage 10
    (median daily ETHUSDT close 1860.175 over the benchmark window 2026-05-22..2026-08-19)
    and every entry goes through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The resting take-profit limit stays reduce-only. The added
    ``stop_loss_pct`` loss exit (not in the source) cancels orders, including the resting
    take profit, and latches reduce-only closes until flat when a completed bar low
    breaches the percentage below the actual average entry; an unexpected short is closed.
    """

    def __init__(self, config: SmaCrossoverTakeProfitConfig) -> None:
        if config.short_period >= config.long_period:
            raise ValueError("short_period must be less than long_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.short_sma = SimpleMovingAverage(config.short_period)
        self.long_sma = SimpleMovingAverage(config.long_period)
        self.previous_short: float | None = None
        self.previous_long: float | None = None
        self.entry_order_id = None
        self.pending_take_profit_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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

        previous_short = self.previous_short
        previous_long = self.previous_long
        self._update_indicators(bar.close.as_double())
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return

        if (
            previous_short is None
            or previous_long is None
            or not self.short_sma.initialized
            or not self.long_sma.initialized
        ):
            return

        if not crossed_above(
            previous_short,
            previous_long,
            self.short_sma.value,
            self.long_sma.value,
        ):
            return
        if self.portfolio.is_net_long(self.config.instrument_id) or self._has_pending_orders():
            return

        self._submit_entry(bar.close.as_double())

    def _update_indicators(self, close: float) -> None:
        """Advance both averages and retain their values for crossover detection."""
        self.short_sma.update_raw(close)
        self.long_sma.update_raw(close)
        if self.short_sma.initialized and self.long_sma.initialized:
            self.previous_short = self.short_sma.value
            self.previous_long = self.long_sma.value

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, signal_close: float) -> None:
        quantity = self._qty(signal_close)
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.entry_order_id = order.client_order_id
        self.pending_take_profit_price = signal_close + self.config.take_profit_offset
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        """Place the source limit exit after each entry fill, including partial fills."""
        if event.client_order_id != self.entry_order_id or self.instrument is None:
            return
        if self.pending_take_profit_price is None:
            return

        price = self.instrument.make_price(self.pending_take_profit_price)
        exit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=event.last_qty,
            price=price,
            reduce_only=True,
        )
        self.submit_order(exit_order)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.short_sma.reset()
        self.long_sma.reset()
        self.previous_short = None
        self.previous_long = None
        self.entry_order_id = None
        self.pending_take_profit_price = None
        self._exit_pending = False
        self._deferred_entry = None
