from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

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

STRATEGY_SLUG = "trailing-stop-loss-percent-strategy"


@dataclass(frozen=True)
class TrailingStopBarState:
    """Return the source stop and completed-bar position decision."""

    stop_price: float
    stop_hit: bool
    enter_long: bool
    exit_long: bool


def evaluate_source_bar(
    high: float,
    low: float,
    trailing_stop_percent: float,
    is_long: bool,
) -> TrailingStopBarState:
    """Reproduce the source's per-bar high reset and long-only lifecycle."""
    if not isfinite(high) or high <= 0.0:
        raise ValueError("high must be finite and positive")
    if not isfinite(low) or low <= 0.0 or low > high:
        raise ValueError("low must be finite, positive, and no greater than high")
    if not isfinite(trailing_stop_percent) or trailing_stop_percent < 0.1:
        raise ValueError("trailing_stop_percent must be finite and at least 0.1")
    stop_price = high * (1.0 - trailing_stop_percent / 100.0)
    stop_hit = low <= stop_price
    return TrailingStopBarState(
        stop_price=stop_price,
        stop_hit=stop_hit,
        enter_long=not is_long,
        exit_long=is_long and stop_hit,
    )


class TrailingStopLossPercentStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ trailing-stop-percent migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    entry_day: PositiveInt = 1
    entry_month: PositiveInt = 1
    entry_year: PositiveInt = 2023
    trailing_stop_percent: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class TrailingStopLossPercentStrategy(Strategy):
    """Stay long and apply the source's current-bar high percentage stop.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 1.0 maps to ``order_fraction`` 1.0 at leverage 1,
    so new entries are rejected while current equity is below ``initial_capital``). The
    source stop is re-anchored to each bar high and is not a loss exit, so a
    ``stop_loss_pct`` breach from the actual average fill (``avg_px_open``) on a completed
    bar cancels open orders and closes reduce-only through a persistent latch until flat
    with nothing pending; a position without a strategy record is closed the same way.
    """

    def __init__(self, config: TrailingStopLossPercentStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.entry_day > 31:
            raise ValueError("entry_day must be less than or equal to 31")
        if config.entry_month > 12:
            raise ValueError("entry_month must be less than or equal to 12")
        if config.entry_year < 1970:
            raise ValueError("entry_year must be at least 1970")
        if config.trailing_stop_percent < 0.1:
            raise ValueError("trailing_stop_percent must be at least 0.1")
        self.instrument: Instrument | None = None
        self.stop_price: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._loss_hit(high, low, is_long=True)):
            if self._latch_exit(is_long):
                return
            is_long = False

        # The source resets its recorded high on every entry call, so the
        # effective stop is based on the current completed bar rather than a peak.
        bar_state = evaluate_source_bar(
            high,
            low,
            float(self.config.trailing_stop_percent),
            is_long,
        )
        self.stop_price = bar_state.stop_price

        if bar_state.exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # The source's enterTrade value is always true; its date inputs are inert.
        if bar_state.enter_long and not self._has_pending():
            self._enter_long(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.stop_price = None

    def on_reset(self) -> None:
        self.stop_price = None
        self._exit_pending = False
