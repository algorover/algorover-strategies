from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


def build_grid_lines(lower_bound: float, grid_width: float, grid_qty: int) -> list[float]:
    return [lower_bound + grid_width * i for i in range(grid_qty)]


class AdaptiveBoundsGridLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_auto_bounds: bool = True
    bound_source: str = "hi_low"
    bound_lookback: PositiveInt = 250
    bound_deviation: PositiveFloat = 0.10
    manual_upper_bound: PositiveFloat = 0.285
    manual_lower_bound: PositiveFloat = 0.225
    grid_qty: PositiveInt = 30
    max_legs_per_cycle: PositiveInt = 29
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 30


class AdaptiveBoundsGridLong(Strategy):
    """Adaptive auto-bounds long-only grid with optional average bounds.

    FMZ index 3666 (Adaptive-Grid-Trading-Strategy-Based-on-Quantitative-Trading-Platform.md).
  Thirty grid lines; buy below each line, close leg when price recovers above line.
    Auto bounds from rolling high/low or SMA with deviation; manual bounds optional.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Managed ``order_fraction``
    preserves Pine's ``initial_balance/(gridQty-1)`` sizing per leg while the
    shared exposure budget caps filled and same-cycle reserved legs.

    Changelog 2026-08-17: initial port; trade on prior-bar grid then
    recalc bounds (Pine updates auto bounds after the loop).
    Changelog 2026-11-11 (EP-362, EP-363): legs crossed on one bar go out as a
    single market order and a grid leg counts as open only once its share of
    that order fills; a resumed instance that is flat with no live orders
    drops the restored legs and risk state.
    Changelog 2026-11-23 (EP-633, EP-635): legs exiting on one bar go out as a
    single reduce-only order sized from the net position, and a leg counts as
    closed only once its share of that order fills, so a denied exit is retried
    on the next bar. A stop or max-hold exit latches until the account is flat
    with nothing pending, re-closing on each bar instead of clearing the grid
    and entry price on submit.
    """

    def __init__(self, config: AdaptiveBoundsGridLongConfig) -> None:
        super().__init__(config)
        if config.grid_qty < 3:
            raise ValueError("grid_qty must be at least 3")
        if config.bound_source not in ("hi_low", "average"):
            raise ValueError("bound_source must be hi_low or average")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bound_lookback))
        self._order_open: list[bool] = [False] * int(config.grid_qty)
        # client_order_id -> {"legs": [[grid index, leg qty], ...], "filled": qty, "price": bar close}
        self._pending_legs: dict[str, dict] = {}
        self._grid_lines: list[float] = []
        self._entry_price = 0.0
        self._hold_bars = 0
        # Stop/max-hold exit submitted; cleared only once flat with nothing pending.
        self._risk_exiting = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._reconcile_restored_legs()
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._closes.append(data.close.as_double())
            if len(self._closes) >= int(self.config.bound_lookback):
                self._rebuild_grid()

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        lookback = int(self.config.bound_lookback)
        if len(self._closes) < lookback:
            self._closes.append(close)
            if len(self._closes) >= lookback:
                self._rebuild_grid()
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._risk_exiting:
            self._continue_risk_exit(is_long=is_long)
            self._closes.append(close)
            self._rebuild_grid()
            return
        if self._flatten_if_risk_exit(close, is_long=is_long):
            self._closes.append(close)
            self._rebuild_grid()
            return

        if not self._has_pending() and self._grid_lines:
            grid_lines = self._grid_lines
            active_legs = sum(1 for flag in self._order_open if flag)
            current_gross_exposure = self._current_gross_exposure(close)
            batch_reserved_exposure = 0.0
            batch: list[tuple[int, object]] = []

            for i in range(len(grid_lines)):
                if (
                    close < grid_lines[i]
                    and not self._order_open[i]
                    and i < len(grid_lines) - 1
                    and active_legs < int(self.config.max_legs_per_cycle)
                ):
                    sized = self._size_leg(
                        close,
                        current_gross_exposure=current_gross_exposure,
                        reserved_open_order_exposure=batch_reserved_exposure,
                    )
                    if sized is not None:
                        quantity, reserved = sized
                        batch.append((i, quantity))
                        active_legs += 1
                        batch_reserved_exposure += reserved
                    else:
                        break
            if batch:
                self._buy_legs(close, batch)

            exiting: list[int] = []
            for i in range(len(grid_lines)):
                if close > grid_lines[i] and i != 0 and self._order_open[i - 1]:
                    if is_long:
                        exiting.append(i - 1)
                    else:
                        # No position backs this leg any more.
                        self._order_open[i - 1] = False
            if exiting:
                self._sell_legs(close, exiting)

            if not any(self._order_open) and not is_long:
                self._clear_risk_state()

        self._closes.append(close)
        self._rebuild_grid()

    def _rebuild_grid(self) -> None:
        upper, lower = self._bounds()
        grid_width = (upper - lower) / (int(self.config.grid_qty) - 1)
        self._grid_lines = build_grid_lines(lower, grid_width, int(self.config.grid_qty))

    def _bounds(self) -> tuple[float, float]:
        if not self.config.use_auto_bounds:
            return float(self.config.manual_upper_bound), float(self.config.manual_lower_bound)
        window = list(self._closes)
        dev = float(self.config.bound_deviation)
        if self.config.bound_source == "average":
            avg = sum(window) / len(window)
            return avg * (1.0 + dev), avg * (1.0 - dev)
        highest = max(window)
        lowest = min(window)
        return highest * (1.0 + dev), lowest * (1.0 - dev)

    def _size_leg(
        self,
        price: float,
        *,
        current_gross_exposure: float,
        reserved_open_order_exposure: float,
    ):
        """(leg quantity, reserved notional) for one grid leg; None when sizing rejects it."""
        sized = self._leg_qty(
            price,
            current_gross_exposure=current_gross_exposure,
            reserved_open_order_exposure=reserved_open_order_exposure,
        )
        if sized is None:
            return None
        quantity, _, actual_notional = sized
        return quantity, actual_notional

    def _buy_legs(self, price: float, batch: list[tuple[int, object]]) -> None:
        """One market order for every leg crossed on this bar.

        The Runtime denies a second order while the first is unconfirmed, so one
        order per leg would leave all but the first denied. Legs are marked open
        from fills in ``on_order_filled``, never on submit.
        """
        assert self.instrument is not None
        total = self.instrument.make_qty(sum(quantity.as_decimal() for _, quantity in batch))
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=total,
        )
        self._pending_legs[str(order.client_order_id)] = {
            "legs": [[i, quantity.as_double()] for i, quantity in batch],
            "filled": 0.0,
            "price": float(price),
        }
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        key = str(event.client_order_id)
        pending = self._pending_legs.get(key)
        if pending is None:
            return
        pending["filled"] += float(event.last_qty)
        order = self.cache.order(event.client_order_id)
        done = order is None or order.is_closed
        if pending.get("side") == "exit":
            # A leg closes once its whole share has filled; the rest stay open
            # and are exited again on later bars.
            end = 0.0
            for i, quantity in pending["legs"]:
                end += quantity
                if done or pending["filled"] >= end - 1e-12:
                    self._order_open[i] = False
            if done:
                self._pending_legs.pop(key, None)
            return
        # A leg is open once any of its share has filled; legs past the filled
        # quantity stay closed and are evaluated again on later bars.
        start = 0.0
        for i, quantity in pending["legs"]:
            if pending["filled"] > start:
                self._order_open[i] = True
            start += quantity
        if self._entry_price <= 0.0:
            self._mark_entry(pending["price"])
        if done:
            self._pending_legs.pop(key, None)

    def _drop_pending_legs(self, event) -> None:
        # Filled entry shares are already marked open and filled exit shares
        # closed; the remaining legs keep their state and are retried.
        self._pending_legs.pop(str(event.client_order_id), None)

    def on_order_denied(self, event) -> None:
        self._drop_pending_legs(event)

    def on_order_rejected(self, event) -> None:
        self._drop_pending_legs(event)

    def on_order_canceled(self, event) -> None:
        self._drop_pending_legs(event)

    def on_order_expired(self, event) -> None:
        self._drop_pending_legs(event)

    def _reconcile_restored_legs(self) -> None:
        """Drop restored leg state the account no longer backs (EP-363).

        The platform restores the attributes saved before the stop. Pending
        entries whose orders are no longer live are dropped; when the account
        is also flat for this instrument, no grid leg can still be open.
        """
        live = {
            str(order.client_order_id)
            for order in list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
            + list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
        }
        self._pending_legs = {key: value for key, value in self._pending_legs.items() if key in live}
        if self._pending_legs or not self.portfolio.is_flat(self.config.instrument_id):
            return
        stale = sum(1 for flag in self._order_open if flag)
        if stale or self._entry_price > 0.0:
            self.log.warning(f"Flat with no live orders on start; clearing {stale} restored grid legs")
        self._order_open = [False] * int(self.config.grid_qty)
        self._clear_risk_state()

    def _sell_legs(self, price: float, legs: list[int]) -> None:
        """One reduce-only market order for every leg exiting on this bar (EP-635).

        The quantity is taken once from the net position, so the bar can never
        ask to reduce more than is held. Legs close from fills, never on submit.
        """
        active_leg_count = sum(1 for flag in self._order_open if flag)
        quantity = self._reduce_legs_quantity(
            exit_leg_count=len(legs),
            active_leg_count=active_leg_count,
        )
        if quantity is None:
            self.log.warning(f"No reducible position for {len(legs)} exiting grid legs; retrying next bar")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            reduce_only=True,
        )
        share = quantity.as_double() / len(legs)
        self._pending_legs[str(order.client_order_id)] = {
            "legs": [[i, share] for i in legs],
            "filled": 0.0,
            "price": float(price),
            "side": "exit",
        }
        self.submit_order(order)

    def _reduce_legs_quantity(self, *, exit_leg_count: int, active_leg_count: int):
        """Reduce-only quantity for ``exit_leg_count`` of the open legs, from the live net position."""
        if self.instrument is None or active_leg_count <= 0 or exit_leg_count <= 0:
            return None
        net_position = abs(float(self.portfolio.net_position(self.config.instrument_id)))
        if net_position <= 0.0:
            return None
        if exit_leg_count >= active_leg_count:
            quantity = self.instrument.make_qty(net_position, round_down=True)
        else:
            quantity = self.instrument.make_qty(
                net_position * exit_leg_count / active_leg_count,
                round_down=True,
            )
            if quantity.as_double() <= 0.0:
                quantity = self.instrument.make_qty(net_position, round_down=True)
        return quantity if quantity.as_double() > 0.0 else None

    def _leg_qty(
        self,
        price: float,
        *,
        current_gross_exposure: float,
        reserved_open_order_exposure: float,
    ):
        current_equity, _, _ = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive_bounds_grid_long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive_bounds_grid_long",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity, decision.target_notional, minimums.actual_notional

    def _current_gross_exposure(self, price: float) -> float:
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(
            abs(position.quantity.as_double()) * price * multiplier
            for position in positions
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0
        self._risk_exiting = False

    def _risk_exit(self, close: float) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool) -> bool:
        if not (is_long or self._entry_price > 0.0):
            return False
        self._hold_bars += 1
        if not self._risk_exit(close):
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        # EP-633: keep legs and entry until the close is confirmed by a flat account.
        self._risk_exiting = True
        return True

    def _continue_risk_exit(self, *, is_long: bool) -> None:
        """Follow a latched stop/max-hold exit until flat with nothing pending."""
        if self._has_pending():
            return
        if is_long:
            self.log.warning("Risk exit still holds a position; closing reduce-only again")
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._order_open = [False] * int(self.config.grid_qty)
        self._pending_legs = {}
        self._clear_risk_state()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._order_open = [False] * int(self.config.grid_qty)
        self._pending_legs = {}
        self._grid_lines = []
        self._clear_risk_state()
