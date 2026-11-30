from __future__ import annotations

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


STRATEGY_SLUG = "time-stepped-pyramid-long"


class TimeSteppedPyramidLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    max_dca_entries: PositiveInt = 6
    take_profit_pct: PositiveFloat = 2.5
    stop_loss_enabled: bool = True
    stop_loss_pct: PositiveFloat = 9.0
    exit_at_session_end: bool = False
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TimeSteppedPyramidLong(Strategy):
    """Daily session DCA pyramid long with average-entry percent brackets.

    FMZ index 3459 (Time-stepped-Pyramiding-Simple-Quant-Strategy.md). Executable
    Pine opens one long leg at each ``sessionTime`` window start until
    ``posCount`` legs; ``q = strategy.equity / posCount``. Each leg has percent
    TP/SL via ``strategy.exit``; optional session-end flat. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``. On daily bars each bar proxies one session start.
    NETTING approximates per-leg exits with average-entry brackets.

    Managed runtime (Strategy Refactor V3): each leg is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy
    ``notional_fraction / max_dca_entries``) against the Runtime exposure snapshot,
    so filled legs and reserved opening orders count against the cap. The source
    bounds a cycle to ``max_dca_entries`` legs, at most one per bar. A take-profit
    or stop hit cancels orders and closes reduce-only through a persistent latch
    until flat with nothing pending. After a restart the brackets are rebuilt from
    the position's ``avg_px_open`` and no further legs are added to that position;
    a long without a usable average price is latch-closed.

    Changelog 2026-08-14: bracket exit runs before pending gate; no same-bar
    re-entry after TP/SL flat.
    Changelog 2026-09-26: Strategy Refactor V3 managed per-leg sizing and exit latch.
    """

    def __init__(self, config: TimeSteppedPyramidLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_dca_entries) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * max_dca_entries exceeds exposure envelope")
        if not config.stop_loss_enabled:
            raise ValueError("stop_loss_enabled must be true: the loss exit is mandatory")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._legs = 0
        self._cycle_active = False
        self._avg_entry = 0.0
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)

        if self._exit_pending:
            self._latch_exit(not self.portfolio.is_flat(instrument_id))
            if self._exit_pending:
                return
            is_long = False

        if is_long:
            self._refresh_avg_entry()
            if self._avg_entry <= 0.0 or self._check_bracket_exit(close):
                self._clear_cycle()
                self._latch_exit(True)
                return

        if self._has_pending():
            return

        if self._legs < int(self.config.max_dca_entries):
            if self._legs == 0 and not is_long:
                self._cycle_active = True
            if self._cycle_active:
                self._enter_leg(close)
                self._legs += 1

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        del trade

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _clear_cycle(self) -> None:
        self._legs = 0
        self._cycle_active = False
        self._avg_entry = 0.0

    def _refresh_avg_entry(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        self._avg_entry = float(positions[0].avg_px_open) if positions else 0.0

    def _check_bracket_exit(self, close: float) -> bool:
        if self._avg_entry <= 0.0:
            return False
        if close * 100.0 >= self._avg_entry * (100.0 + float(self.config.take_profit_pct)):
            return True
        return close * 100.0 <= self._avg_entry * (100.0 - float(self.config.stop_loss_pct))

    def _enter_leg(self, price: float) -> None:
        quantity = self._leg_qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _leg_qty(self, price: float):
        """Size one leg from the Runtime snapshot; filled legs and reservations count."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._clear_cycle()
        self._exit_pending = False
