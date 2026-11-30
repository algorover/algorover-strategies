from __future__ import annotations

from dataclasses import dataclass

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fixed-grid-trading-strategy"
GRID_LEVEL_COUNT = 10


@dataclass(frozen=True)
class GridLevels:
    """The ten source buy and sell thresholds, ordered from level one to ten."""

    buy: tuple[float, ...]
    sell: tuple[float, ...]


def calculate_grid_levels(starting_price: float, grid_percent: float) -> GridLevels:
    """Calculate the fixed thresholds using the formulas in the FMZ source."""
    if starting_price <= 0:
        raise ValueError("starting_price must be positive")
    if grid_percent <= 0:
        raise ValueError("grid_percent must be positive")

    step = starting_price * grid_percent / 100.0
    buy = tuple(starting_price - step * level for level in range(1, GRID_LEVEL_COUNT + 1))
    sell = tuple(buy_price + step for buy_price in buy)
    return GridLevels(buy=buy, sell=sell)


class FixedGridSignal:
    """Evaluate the source close-price conditions against fixed grid levels."""

    def __init__(self, starting_price: float = 40500.0, grid_percent: float = 1.0) -> None:
        self.levels = calculate_grid_levels(starting_price, grid_percent)

    def action(self, close: float, *, is_long: bool) -> str | None:
        """Return ENTER or EXIT while preserving the source condition ordering.

        The Pine strategy uses the default single-entry pyramiding limit. Its exit
        calls omit ``from_entry``, so any active sell condition closes the one long
        position rather than pairing an exit with the same-numbered entry.
        """
        if close <= 0:
            raise ValueError("close must be positive")
        if is_long:
            return "EXIT" if any(close > price for price in self.levels.sell) else None
        return "ENTER" if any(close < price for price in self.levels.buy) else None


class FixedGridTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 432351 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    starting_price: PositiveFloat = 40500.0
    grid_percent: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: int = 0
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.11


class FixedGridTradingStrategy(Strategy):
    """Trade the source daily-close fixed grid as a single long position.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (current equity, gross position, reserved opening orders);
    the source's single-entry pyramiding default is kept, so at most one long is open.
    The added ``stop_loss_pct`` loss exit (the source has none) closes reduce-only when a
    completed bar's low breaches the percentage below the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending. A position
    without a strategy position record (restart/external) is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed 1-unit
    quantity, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FixedGridTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.warmup_days < 0:
            raise ValueError("warmup_days must not be negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal = FixedGridSignal(
            starting_price=float(config.starting_price),
            grid_percent=float(config.grid_percent),
        )
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if (
            bar.bar_type != self.config.bar_type
            or self.instrument is None
            or bar.ts_event < self.config.trade_start_ns
        ):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # A short is never opened by this long-only strategy; treat it as unprotected.
        stop_hit = in_position and (is_short or self._stop_hit(bar.low.as_double()))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending_orders():
            return

        action = self.signal.action(bar.close.as_double(), is_long=is_long)
        if action == "ENTER" and not is_long:
            self._submit_entry(bar.close.as_double())
        elif action == "EXIT" and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, price: float) -> None:
        """Submit the single long entry allowed by the source pyramiding default."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self._exit_pending = False
