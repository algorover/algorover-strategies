from __future__ import annotations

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


STRATEGY_SLUG = "random-entry-point-strategy"


class RandomEntryPointStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the volume-modulo long-entry strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    random_integer: PositiveInt = 6
    stop_loss_pct: float = 5.0
    take_profit_pct: PositiveFloat = 15.0
    warmup_days: int = 0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.63


class RandomEntryPointStrategy(Strategy):
    """Enter long from the source volume-modulo signal and exit on close thresholds.

    The FMZ Pine source only implements the long branch described by
    ``volume % random_integer < random_integer / 2``. Profit is evaluated from
    bar closes, and exits use the source's strict percentage comparisons.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    ``notional_fraction`` balance allocation); one long netting position, no adds. The
    source close-based ``stop_loss_pct`` is the loss exit; every exit latches (cancel
    open orders, keep closing reduce-only until flat with nothing pending). An open
    position without deal state (for example after a restart) rebuilds the reference
    price from ``avg_px_open``; a position without a strategy record is closed.
    """

    def __init__(self, config: RandomEntryPointStrategyConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct <= 99.9:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.9")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.warmup_days < 0:
            raise ValueError("warmup_days must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._in_deal = False
        self._start_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = is_long = False
        if in_position and not self._in_deal:
            # Restart (or foreign short): rebuild the long reference from the actual fill.
            entry = self._restored_entry() if is_long else None
            if entry is None:
                self._latch_exit(True)
                return
            self._in_deal = True
            self._start_price = entry
        if self._in_deal:
            profit_pct = self._profit_pct(close, self._start_price)
            if self._exit_signal(
                profit_pct,
                -float(self.config.stop_loss_pct),
                float(self.config.take_profit_pct),
            ):
                self._in_deal = False
                self._start_price = 0.0
                self._latch_exit(in_position)
            return
        if self._has_pending() or in_position:
            return
        volume = bar.volume.as_double()
        if self._entry_signal(volume, int(self.config.random_integer)) and self._enter(close):
            self._in_deal = True
            self._start_price = close

    def _restored_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return None
        return float(positions[0].avg_px_open)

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

    @staticmethod
    def _entry_signal(volume: float, random_integer: int) -> bool:
        """Return the exact long-entry half selected by the Pine modulo expression."""
        if random_integer <= 0:
            raise ValueError("random_integer must be positive")
        return volume % random_integer < float(random_integer) / 2.0

    @staticmethod
    def _profit_pct(close: float, start_price: float) -> float:
        """Return close-to-entry profit in percentage points."""
        if start_price <= 0.0:
            raise ValueError("start_price must be positive")
        return (close / start_price - 1.0) * 100.0

    @staticmethod
    def _exit_signal(profit_pct: float, stop_loss_pct: float, take_profit_pct: float) -> bool:
        """Match the source's strict stop-loss and take-profit comparisons."""
        return profit_pct < stop_loss_pct or profit_pct > take_profit_pct

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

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
        self._in_deal = False
        self._start_price = 0.0
