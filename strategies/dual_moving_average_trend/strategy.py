from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-trend"


def crossover_state(
    previous_short: float,
    previous_long: float,
    current_short: float,
    current_long: float,
) -> tuple[bool, bool]:
    """Return the Pine-compatible upward and downward crossover states."""
    crossed_up = previous_short <= previous_long and current_short > current_long
    crossed_down = previous_short >= previous_long and current_short < current_long
    return crossed_up, crossed_down


def long_stop_breached(low: float, entry_price: float, stop_loss_percent: float) -> bool:
    """Bar-close backup of the resting stop, scaled by 100 to avoid float boundary misses."""
    return low * 100.0 <= entry_price * (100.0 - stop_loss_percent)


def protective_prices(
    entry_price: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[float, float]:
    """Return stop and target prices from the filled long entry price."""
    stop_price = entry_price * (1.0 - stop_loss_percent / 100.0)
    target_price = entry_price * (1.0 + take_profit_percent / 100.0)
    return stop_price, target_price


class DualMovingAverageTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only dual-SMA trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 9
    long_period: PositiveInt = 21
    stop_loss_percent: PositiveFloat = 1.0
    take_profit_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DualMovingAverageTrend(Strategy):
    """Migrate the completed daily-bar behavior of FMZ strategy 482846.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (current equity, gross position, reserved opening orders).
    After the entry fill, reduce-only stop-market and take-profit limit orders rest at the
    configured percentages from the actual fill price. A completed-bar backup check of the
    same stop against the actual average entry price, a net position without a strategy
    position record, and the bearish crossover exit all latch: cancel open orders and keep
    closing reduce-only until actually flat with no pending orders; no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed 1-unit quantity mapped
    to order_fraction), bar-close stop backup and exit latch.
    """

    def __init__(self, config: DualMovingAverageTrendConfig) -> None:
        if config.short_period >= config.long_period:
            raise ValueError("short_period must be less than long_period")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and less than 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.short_sma = SimpleMovingAverage(config.short_period)
        self.long_sma = SimpleMovingAverage(config.long_period)
        self.previous_short: float | None = None
        self.previous_long: float | None = None
        self.entry_order_id: ClientOrderId | None = None
        self.protective_order_ids: set[ClientOrderId] = set()
        self._exit_pending = False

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
        if (
            not self.short_sma.initialized
            or not self.long_sma.initialized
            or previous_short is None
            or previous_long is None
        ):
            return

        crossed_up, crossed_down = crossover_state(
            previous_short,
            previous_long,
            self.short_sma.value,
            self.long_sma.value,
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())

        if self._exit_pending or stop_hit or (crossed_down and is_long) or (
            in_position and not is_long
        ):
            self._latch_exit(in_position)
            return
        if crossed_up and not in_position and not self._has_pending_orders():
            self._submit_entry(bar.close.as_double())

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
        return long_stop_breached(low, entry, float(self.config.stop_loss_percent))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.entry_order_id = None
        self.protective_order_ids.clear()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def on_order_filled(self, event) -> None:
        if event.client_order_id == self.entry_order_id:
            self.entry_order_id = None
            self._submit_protective_orders(event.last_px.as_double(), event.last_qty)
        elif event.client_order_id in self.protective_order_ids:
            self.protective_order_ids.clear()
            self.cancel_all_orders(self.config.instrument_id)

    def _update_indicators(self, close: float) -> None:
        """Update both SMAs and retain their current values for the next bar."""
        self.short_sma.update_raw(close)
        self.long_sma.update_raw(close)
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

    def _submit_entry(self, price: float) -> None:
        quantity = self._entry_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.entry_order_id = order.client_order_id
        self.submit_order(order)

    def _entry_quantity(self, price: float):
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

    def _submit_protective_orders(self, entry_price: float, quantity) -> None:
        """Place independent reduce-only exits and cancel the survivor after a fill."""
        assert self.instrument is not None
        stop_value, target_value = protective_prices(
            entry_price,
            self.config.stop_loss_percent,
            self.config.take_profit_percent,
        )
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_value),
            reduce_only=True,
        )
        target_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            price=self.instrument.make_price(target_value),
            reduce_only=True,
        )
        self.protective_order_ids = {
            stop_order.client_order_id,
            target_order.client_order_id,
        }
        self.submit_order(stop_order)
        self.submit_order(target_order)

    def _close_long_position(self) -> None:
        self.entry_order_id = None
        self.protective_order_ids.clear()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._close_long_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.short_sma.reset()
        self.long_sma.reset()
        self.previous_short = None
        self.previous_long = None
        self.entry_order_id = None
        self.protective_order_ids.clear()
        self._exit_pending = False
