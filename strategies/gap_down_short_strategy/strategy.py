from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class GapBarState:
    """Return structure for daily-close tracking and the current gap signal."""

    session_date: str
    current_daily_close: float
    previous_daily_close: float | None
    gap_down: bool


def update_gap_bar_state(
    *,
    prior_state: GapBarState | None,
    session_date: str,
    open_price: float,
    close: float,
    gap_threshold: float,
) -> GapBarState:
    """Update the prior daily close and return the current hourly gap signal."""
    previous_daily_close = None if prior_state is None else prior_state.previous_daily_close
    if prior_state is not None and session_date != prior_state.session_date:
        previous_daily_close = prior_state.current_daily_close

    gap_down = (
        previous_daily_close is not None
        and open_price - previous_daily_close < -gap_threshold
    )
    return GapBarState(
        session_date=session_date,
        current_daily_close=close,
        previous_daily_close=previous_daily_close,
        gap_down=gap_down,
    )


def should_exit_short(*, low: float, target_price: float, hour: int, exit_hour: int) -> bool:
    """Return whether the source target or fixed UTC time closes the short."""
    return low <= target_price or hour >= exit_hour


STRATEGY_SLUG = "gap-down-short-strategy"


class GapDownShortStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 458137."""

    instrument_id: InstrumentId
    bar_type: BarType
    target_points: PositiveFloat = 50.0
    gap_threshold: PositiveFloat = 150.0
    exit_hour_utc: PositiveInt = 11
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.23


class GapDownShortStrategy(Strategy):
    """Short downward gaps and close at a fixed target or 11:00 UTC.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` of ``initial_capital`` x ``leverage``,
    replacing the legacy fixed 1-unit ``trade_size``). The source target / time exits are
    kept. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar high breaches the percentage above the actual average entry price. Every
    exit latches (cancel open orders, keep closing reduce-only) until flat with nothing
    pending. After a restart the target is rebuilt from ``avg_px_open`` minus
    ``target_points``; a net position without a strategy position record is closed through
    the latch. As in the source, a new gap-down bar may re-enter once flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: GapDownShortStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._gap_state: GapBarState | None = None
        self._target_price: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_gap_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        state, bar_time = self._update_gap_state(bar)
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(bool(positions)):
                return
            positions = []
        if positions:
            own = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(own[0].avg_px_open) if own else 0.0
            if entry <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                self._latch_exit(True)
                return
            if self._target_price is None:
                # Restart without recorded target: rebuild it from the actual average entry.
                self._target_price = entry - float(self.config.target_points)
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            if self._stop_hit(bar.high.as_double(), bar.low.as_double(), entry, is_long=is_long) or should_exit_short(
                low=bar.low.as_double(),
                target_price=self._target_price,
                hour=bar_time.hour,
                exit_hour=int(self.config.exit_hour_utc),
            ):
                self._latch_exit(True)
            return

        if self._has_pending_orders() or not state.gap_down:
            return

        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return
        entry_open = bar.open.as_double()
        self._target_price = entry_open - float(self.config.target_points)
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._target_price = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, entry: float, *, is_long: bool) -> bool:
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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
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

    def _update_gap_state(self, bar: Bar) -> tuple[GapBarState, datetime]:
        """Update session state and return it with the bar opening timestamp."""
        bar_time = datetime.fromtimestamp((bar.ts_event - 1) / 1_000_000_000, tz=timezone.utc)
        state = update_gap_bar_state(
            prior_state=self._gap_state,
            session_date=bar_time.date().isoformat(),
            open_price=bar.open.as_double(),
            close=bar.close.as_double(),
            gap_threshold=float(self.config.gap_threshold),
        )
        self._gap_state = state
        return state, bar_time

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._gap_state = None
        self._target_price = None
        self._exit_pending = False
