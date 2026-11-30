from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "drawdown-target-long-grid"
# Float tolerance for the static leg-budget invariant (e.g. 20 x 0.05 == 1.0).
_ENVELOPE_TOLERANCE = 1e-9


class DrawdownTargetLongGridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_target_pct: PositiveFloat = 5.0
    rebuy_drop_pct: PositiveFloat = 5.0
    # Pine rebuy has no cap; hour bars make unlimited legs explosive vs daily/fixed qty=1.
    max_legs_per_cycle: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    # Pine ``default_qty_value=1`` -> one fixed managed leg of
    # initial_capital x leverage x order_fraction (never compounding live equity).
    order_fraction: PositiveFloat = 0.05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DrawdownTargetLongGrid(Strategy):
    """Long grid that adds on drawdown and closes all at target profit.

    FMZ index 2984 (Long-Grid-Strategy-Based-on-Drawdown-and-Target-Profit.md).
    Anchors ``initial_price`` on first flat-bar entry; while close is at or below
    the rebuy threshold versus that anchor, submits another long leg; flattens
    when close reaches the profit target and restarts on the next flat bar.

    Topology: cross-event long pyramid in one netting position. At most one leg
    is submitted per completed bar and only when the strategy has no working
    order, so every leg is sized by the shared capital-fraction decision against
    a fresh Runtime snapshot that already contains the filled legs (gross) and
    any reserved opening order. The leg count is bounded by
    ``max_legs_per_cycle`` and the static invariant
    ``order_fraction x max_legs_per_cycle <= max_total_exposure_fraction``.

    Deviations from Pine:
    - ``default_qty_type=strategy.fixed, default_qty_value=1`` becomes a fixed
      managed leg notional ``initial_capital x leverage x order_fraction``.
    - ``max_legs_per_cycle`` bounds hourly rebuys; Pine has no cap but uses qty=1.
    - Profit exit cancels open orders first and is not blocked by pending entries.
    - Migration-added loss exit: ``stop_loss_pct`` below the actual average fill,
      checked on completed bar lows. Profit, stop and recovery exits cancel open
      orders and latch reduce-only closes until actually flat with no orders.
    - Bar-only perpetual backtest; unused ``initial_date`` input omitted.

    Changelog:
    - 2026-08-12: Freeze leg sizing at cycle equity; cap legs; exit before pending
      gate so target hits are not skipped after dense rebuy streaks.
    - 2026-09-25: V3 managed sizing per leg (fixed initial-capital budget, current
      equity exposure cap), percent stop from the average fill, exit latch.
    """

    def __init__(self, config: DrawdownTargetLongGridConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if (
            config.order_fraction * int(config.max_legs_per_cycle)
            > config.max_total_exposure_fraction + _ENVELOPE_TOLERANCE
        ):
            raise ValueError("order_fraction x max_legs_per_cycle exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in (0, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._initial_price: float | None = None
        self._cycle_active = False
        self._legs_this_cycle = 0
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

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)

        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(is_long, is_short)
            return

        # Profit exit is evaluated even with pending entry orders (cancel first).
        if self._initial_price is not None and is_long:
            target = self._initial_price * (1.0 + float(self.config.profit_target_pct) / 100.0)
            if close >= target:
                self._run_exit_latch(is_long, is_short)
                return

        if self._has_pending():
            return

        # Flat -> open a new cycle (Pine: if not active_trade).
        if not is_long:
            self._initial_price = close
            self._cycle_active = True
            self._legs_this_cycle = 0
            if self._enter(close):
                self._legs_this_cycle = 1
            return

        if not self._cycle_active or self._initial_price is None:
            # Recover: long without cycle state -> flatten and wait for a clean restart.
            self._run_exit_latch(is_long, is_short)
            return

        rebuy = self._initial_price * (1.0 - float(self.config.rebuy_drop_pct) / 100.0)
        if close <= rebuy and self._legs_this_cycle < int(self.config.max_legs_per_cycle):
            if self._enter(close):
                self._legs_this_cycle += 1

    # ------------------------------------------------------------------ events

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    # ------------------------------------------------------------ order state

    def _reset_cycle(self) -> None:
        self._cycle_active = False
        self._initial_price = None
        self._legs_this_cycle = 0

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """End the cycle; cancel orders and close reduce-only until flat with no orders."""
        self._exit_pending = True
        self._reset_cycle()
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    # --------------------------------------------------------------- openings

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

    def _quantity(self, price: float) -> Quantity | None:
        """Size one grid leg from the Runtime snapshot (filled legs + reserved orders)."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    # --------------------------------------------------------------- lifecycle

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._reset_cycle()
        self._exit_pending = False
