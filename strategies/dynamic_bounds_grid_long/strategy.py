from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-bounds-grid-long"


def build_grid_lines(lower_bound: float, grid_width: float, grid_qty: int) -> list[float]:
    return [lower_bound + grid_width * i for i in range(grid_qty)]


class DynamicBoundsGridLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_auto_bounds: bool = True
    bound_lookback: PositiveInt = 250
    bound_deviation: PositiveFloat = 0.10
    grid_qty: PositiveInt = 8
    max_legs_per_cycle: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.142857
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicBoundsGridLong(Strategy):
    """Long-only dynamic price grid with auto bounds and per-line legs.

    FMZ index 3069 (基于动态网格交易策略Dynamic-Grid-Trading-Strategy.md).
    Executable Pine: auto bounds from ``highest(close,L)*(1+dev)`` / ``lowest(close,L)*(1-dev)``,
    eight grid lines, buy when ``close < line[i]`` (``i < gridQty-1``), close leg when
    ``close > line[i]`` for prior leg ``i-1``. Pine sizes each leg at
    ``initial_capital/(gridQty-1)``; managed ``order_fraction`` (1/7 per Pine default) of
    ``initial_capital x leverage`` preserves that. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Bar-close grid triggers replace tick limit orders.

    Strategy Refactor V3 (2026-09-25): each leg is sized by its own shared capital-fraction
    decision with a fresh Runtime snapshot, so legs submitted earlier on the same bar are
    counted once as reserved/open exposure. ``order_fraction x max_legs_per_cycle`` must fit
    inside ``max_total_exposure_fraction`` <= 1 (validated). A leg exit sells the actual net
    position divided by the active leg count, reduce-only. The grid ledger is cleared once
    the account is flat with nothing pending. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar low breaches the percentage below
    the actual average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: DynamicBoundsGridLongConfig) -> None:
        super().__init__(config)
        if config.grid_qty < 3:
            raise ValueError("grid_qty must be at least 3")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_legs_per_cycle) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_legs_per_cycle exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bound_lookback))
        self._order_open: list[bool] = [False] * int(config.grid_qty)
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
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        if not is_long:
            # Flat with nothing pending: the grid ledger must be empty too.
            self._order_open = [False] * int(self.config.grid_qty)

        close = bar.close.as_double()
        self._closes.append(close)
        if len(self._closes) < int(self.config.bound_lookback):
            return

        upper, lower = self._bounds()
        grid_width = (upper - lower) / (int(self.config.grid_qty) - 1)
        grid_lines = build_grid_lines(lower, grid_width, int(self.config.grid_qty))
        active_legs = sum(1 for flag in self._order_open if flag)
        entries_blocked = False

        for i in range(len(grid_lines)):
            if (
                close < grid_lines[i]
                and not self._order_open[i]
                and i < len(grid_lines) - 1
                and active_legs < int(self.config.max_legs_per_cycle)
                and not entries_blocked
            ):
                if self._buy_leg(close):
                    self._order_open[i] = True
                    active_legs += 1
                else:
                    entries_blocked = True

        remaining = self._net_position()
        for i in range(len(grid_lines)):
            if close > grid_lines[i] and i != 0 and self._order_open[i - 1]:
                legs_before = sum(1 for flag in self._order_open if flag)
                self._order_open[i - 1] = False
                if is_long and remaining > 0.0:
                    remaining -= self._close_one_leg(remaining, legs_before)

    def _bounds(self) -> tuple[float, float]:
        window = list(self._closes)
        highest = max(window)
        lowest = min(window)
        dev = float(self.config.bound_deviation)
        return highest * (1.0 + dev), lowest * (1.0 - dev)

    def _buy_leg(self, price: float) -> bool:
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

    def _close_one_leg(self, remaining: float, active_legs: int) -> float:
        """Sell one leg's share of the actual remaining position, reduce-only."""
        assert self.instrument is not None
        if active_legs <= 1:
            raw = remaining
        else:
            raw = remaining / active_legs
        quantity = self.instrument.make_qty(raw, round_down=True)
        if quantity.as_double() <= 0.0:
            return 0.0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        return quantity.as_double()

    def _net_position(self) -> float:
        return max(float(self.portfolio.net_position(self.config.instrument_id)), 0.0)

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._order_open = [False] * int(self.config.grid_qty)
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size one grid leg from a fresh Runtime snapshot (earlier same-bar legs included)."""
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
        self._closes.clear()
        self._order_open = [False] * int(self.config.grid_qty)
        self._exit_pending = False
