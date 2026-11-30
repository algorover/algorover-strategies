from __future__ import annotations

from datetime import UTC, datetime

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


STRATEGY_SLUG = "dynamic-position-management-daily-trading-strategy"


def stop_hit(avg_entry_price: float | None, low: float, stop_loss_pct: float) -> bool:
    """Long percent stop from the actual average fill, compared scaled by 100; unknown entry fails closed."""
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)


class DynamicPositionManagementDailyTradingStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_target_pct: PositiveFloat = 0.3
    loss_target_pct: PositiveFloat = 0.2
    start_year: PositiveInt = 2021
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicPositionManagementDailyTradingStrategy(Strategy):
    """Maintain the reachable long-only lifecycle of FMZ strategy 452698.

    The Pine source runs on completed daily bars. Its first flat-state branch opens
    a long, which makes the following short-entry branch unreachable. A profitable
    long is closed and replaced at the same daily close. The configured short loss
    threshold is retained because it is a source input, although no reachable source
    transition can create a short position.

    Managed runtime (Strategy Refactor V3): the legacy ``equity_fraction`` 2.0 of the
    live balance maps to ``leverage`` 2 x ``order_fraction`` 1.0 of ``initial_capital``
    through the shared ``capital_fraction_decision`` with the Runtime exposure
    snapshot, so new entries are rejected while current equity is below initial
    capital. A profit replacement closes reduce-only first and re-opens only from
    ``on_position_closed`` once flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) is checked on completed daily
    bars against the actual average fill and latches a reduce-only exit until flat.
    """

    def __init__(self, config: DynamicPositionManagementDailyTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: float | None = None
        self._has_previous_day = False
        self._long_open = False
        self._entry_price_long: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._exit_pending = True
            self._long_open = False
            self._entry_price_long = None
            self._has_previous_day = True
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return

        close = bar.close.as_double()
        bar_year = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC).year
        action = self._daily_action(
            has_previous_day=self._has_previous_day,
            bar_year=bar_year,
            start_year=self.config.start_year,
            long_open=self._long_open,
            entry_price=self._entry_price_long,
            close=close,
            profit_target_pct=self.config.profit_target_pct,
        )
        self._has_previous_day = True

        if action == "hold":
            return
        if action == "enter":
            if self._enter_long(close):
                self._long_open = True
                self._entry_price_long = close
            return

        # Close the profitable long first; re-open only once actually flat.
        self._long_open = False
        self._entry_price_long = None
        self._deferred_entry = close
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self._has_pending():
            return
        if self._enter_long(price):
            self._long_open = True
            self._entry_price_long = price

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    @staticmethod
    def _daily_action(
        *,
        has_previous_day: bool,
        bar_year: int,
        start_year: int,
        long_open: bool,
        entry_price: float | None,
        close: float,
        profit_target_pct: float,
    ) -> str:
        """Return one of ``hold``, ``enter``, or ``replace`` for a daily close."""
        if not has_previous_day or bar_year < start_year:
            return "hold"
        if not long_open:
            return "enter"
        if entry_price is None or entry_price <= 0.0:
            return "hold"
        target_price = entry_price * (1.0 + profit_target_pct / 100.0)
        if close >= target_price:
            return "replace"
        return "hold"

    def _enter_long(self, price: float) -> bool:
        quantity = self._qty(price)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._has_previous_day = False
        self._long_open = False
        self._entry_price_long = None
