from __future__ import annotations

from collections import deque
from decimal import Decimal, ROUND_FLOOR
from math import isfinite, log

from nautilus_trader.model.data import BarType, QuoteTick
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.events import (
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderRejected,
)
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import is_reduce_only
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from .sizing import approve_tp


from .policy import (
    NS_PER_MINUTE, TP_VOL_WINDOW_RETURNS, TP_VOL_MIN_RETURNS, GRID_BID, GRID_ASK, TP_BID, TP_ASK, TpLot, TpKey, TpBook, directional_notional_caps, log_grid_targets, one_hour_volatility_bps, volatility_tp_distance_bps, tp_target_price
)


class RoundGridMmV29Config(ManagedStrategyConfig, frozen=True):
    """AlgoRover-compatible configuration for the original Rust V32 scale."""

    instrument_id: InstrumentId
    bar_type: BarType
    max_grid_long_equity_multiple: float = 0.70
    max_grid_short_equity_multiple: float = 0.70
    max_total_long_equity_multiple: float = 1.0
    max_total_short_equity_multiple: float = 1.0
    grid_step_bps: float = 25.0
    grid_count: int = 2
    tp_vol_multiplier: float = 0.60
    tp_min_grid_steps: float = 0.10
    tp_max_grid_steps: float = 5.0


class RoundGridMmV29(Strategy):
    """V32 log-grid/volatility policy with original sizing and independent TPs.

    The class and package names remain unchanged so the existing private local
    AlgoRover installation continues to resolve without publishing a new slug.
    """

    def __init__(self, config: RoundGridMmV29Config) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self._grid_orders: dict[str, dict[float, ClientOrderId]] = {
            GRID_BID: {},
            GRID_ASK: {},
        }
        self._order_kind: dict[str, tuple[str, float | None]] = {}
        self._tp_orders: dict[TpKey, ClientOrderId] = {}
        self._tp_order_key_by_id: dict[str, TpKey] = {}
        self._tp_retry_at_bbo: set[TpKey] = set()
        self._tp_retry_blocked: set[TpKey] = set()
        self._tp_book = TpBook()
        self._last_bbo: tuple[float, float] | None = None

        self._vol_current_minute_index: int | None = None
        self._vol_current_minute_close = 0.0
        self._vol_last_completed_close: float | None = None
        self._vol_returns_1m: deque[float] = deque(maxlen=TP_VOL_WINDOW_RETURNS)

        self._decision_active = False
        self._stopping = False

    def _validate_config(self) -> None:
        if self.config.max_equivalent_leverage is None:
            raise ValueError("max_equivalent_leverage must be configured")
        positive = (
            self.config.leverage,
            self.config.order_fraction,
            self.config.max_equivalent_leverage,
            self.config.max_total_exposure_fraction,
            self.config.initial_capital,
            self.config.max_grid_long_equity_multiple,
            self.config.max_grid_short_equity_multiple,
            self.config.max_total_long_equity_multiple,
            self.config.max_total_short_equity_multiple,
            self.config.grid_step_bps,
            self.config.tp_vol_multiplier,
            self.config.tp_min_grid_steps,
            self.config.tp_max_grid_steps,
        )
        if any(not isfinite(float(value)) or float(value) <= 0.0 for value in positive):
            raise ValueError("V32 sizing, limits, grid, and TP values must be finite and positive")
        if int(self.config.grid_count) < 1:
            raise ValueError("grid_count must be at least one")
        if self.config.tp_max_grid_steps < self.config.tp_min_grid_steps:
            raise ValueError("tp_max_grid_steps must be at least tp_min_grid_steps")
        if self.config.max_total_long_equity_multiple < self.config.max_grid_long_equity_multiple:
            raise ValueError("total long cap must cover the grid long cap")
        if self.config.max_total_short_equity_multiple < self.config.max_grid_short_equity_multiple:
            raise ValueError("total short cap must cover the grid short cap")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        if (self.instrument.is_inverse or str(self.instrument.quote_currency) != "USDT"
                or str(self.instrument.get_settlement_currency()) != "USDT"):
            self.log.error("Round Grid requires a linear USDT-settled instrument")
            self.stop()
            return
        existing_orders = (*self.cache.orders_open(), *self.cache.orders_inflight())
        existing_positions = self.cache.positions_open()
        if existing_orders or existing_positions:
            self.log.error(
                "Round Grid recovery unavailable; requires an exclusive flat NETTING account",
            )
            self.stop()
            return
        self.subscribe_quote_ticks(self.config.instrument_id)

    def on_quote_tick(self, tick: QuoteTick) -> None:
        if tick.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        best_bid = tick.bid_price.as_double()
        best_ask = tick.ask_price.as_double()
        if best_bid <= 0.0 or best_ask <= 0.0 or best_bid > best_ask:
            return
        self._last_bbo = (best_bid, best_ask)
        self._run_policy(best_bid, best_ask, int(tick.ts_event))

    def _run_policy(self, best_bid: float, best_ask: float, policy_ts_ns: int) -> None:
        if self._decision_active or self._stopping or self.instrument is None:
            return
        self._decision_active = True
        try:
            mid = (best_bid + best_ask) / 2.0
            self._observe_volatility_mid(policy_ts_ns, mid)
            self._maintain_tp_orders(best_bid, best_ask, mid)

            blocked_bids = {lot.source_price for lot in self._tp_book.lots(TP_ASK)}
            blocked_asks = {lot.source_price for lot in self._tp_book.lots(TP_BID)}
            bid_targets, ask_targets = log_grid_targets(
                best_bid=best_bid,
                best_ask=best_ask,
                price_increment=self.instrument.price_increment.as_double(),
                step_bps=float(self.config.grid_step_bps),
                count=int(self.config.grid_count),
                blocked_bid_sources=blocked_bids,
                blocked_ask_sources=blocked_asks,
                existing_bid_sources=set(self._grid_orders[GRID_BID]),
                existing_ask_sources=set(self._grid_orders[GRID_ASK]),
            )
            self._cancel_stale(GRID_BID, set(bid_targets))
            self._cancel_stale(GRID_ASK, set(ask_targets))
            self._place_grid_targets(GRID_BID, bid_targets, mid)
            self._place_grid_targets(GRID_ASK, ask_targets, mid)
        finally:
            self._decision_active = False

    def _observe_volatility_mid(self, now_ns: int, mid: float) -> None:
        minute_index = now_ns // NS_PER_MINUTE
        if self._vol_current_minute_index is None:
            self._vol_current_minute_index = minute_index
            self._vol_current_minute_close = mid
            return
        current = self._vol_current_minute_index
        if minute_index < current:
            self._vol_current_minute_index = minute_index
            self._vol_current_minute_close = mid
            self._vol_last_completed_close = None
            self._vol_returns_1m.clear()
            return
        if minute_index == current:
            self._vol_current_minute_close = mid
            return
        completed = self._vol_current_minute_close
        if minute_index == current + 1:
            previous = self._vol_last_completed_close
            if previous is not None and previous > 0.0:
                value = log(completed / previous)
                if isfinite(value):
                    self._vol_returns_1m.append(value)
            self._vol_last_completed_close = completed
        else:
            self._vol_last_completed_close = None
            self._vol_returns_1m.clear()
        self._vol_current_minute_index = minute_index
        self._vol_current_minute_close = mid

    def _tp_distance_bps(self) -> float:
        return volatility_tp_distance_bps(
            self._vol_returns_1m,
            grid_step_bps=float(self.config.grid_step_bps),
            multiplier=float(self.config.tp_vol_multiplier),
            min_grid_steps=float(self.config.tp_min_grid_steps),
            max_grid_steps=float(self.config.tp_max_grid_steps),
        )

    def _place_grid_targets(self, kind: str, targets: list[float], mid: float) -> None:
        side = OrderSide.BUY if kind == GRID_BID else OrderSide.SELL
        for price in targets:
            if price in self._grid_orders[kind]:
                continue
            quantity = self._grid_quantity(kind, price, mid)
            if quantity is None:
                break
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=self.instrument.make_price(price),
                time_in_force=TimeInForce.GTC,
                post_only=True,
                tags=[f"v32:{kind}", f"source:{price:.10f}"],
            )
            self._grid_orders[kind][price] = order.client_order_id
            self._order_kind[str(order.client_order_id)] = (kind, price)
            self.submit_order(order)

    def _floor_quantity(self, raw):
        assert self.instrument is not None
        step = self.instrument.size_increment.as_decimal()
        if not step.is_finite() or step <= 0:
            raise ValueError("invalid size increment")
        value = Decimal(str(raw))
        if self.instrument.max_quantity is not None:
            value = min(value, self.instrument.max_quantity.as_decimal())
        value = (value / step).to_integral_value(rounding=ROUND_FLOOR) * step
        return self.instrument.make_qty(value, round_down=True)

    def _grid_quantity(self, kind: str, price: float, mid: float) -> Quantity | None:
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, [self.config.instrument_id])
            current_equity = snapshot.current_equity
            current_gross = snapshot.current_gross_exposure
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                current_gross_exposure=current_gross,
                reserved_open_order_exposure=reserved,
                strategy_size_multiplier=1.0,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=self._floor_quantity,
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="round-grid-mm-v29",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        if not self._directional_capacity_allows(kind, mid, quantity.as_double()):
            return None
        emit_order_sizing_approved(
            strategy_slug="round-grid-mm-v29",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _directional_capacity_allows(self, kind: str, mid: float, candidate: float) -> bool:
        assert self.instrument is not None
        side = OrderSide.BUY if kind == GRID_BID else OrderSide.SELL
        position = self._position_quantity()
        grid_leaves = self._opening_leaves(side, grid_only=True)
        total_leaves = self._opening_leaves(side, grid_only=False)
        multiplier = float(self.instrument.multiplier)
        grid_long, grid_short, total_long, total_short = self._directional_notional_caps()
        if side == OrderSide.BUY:
            return (
                position + grid_leaves + candidate <= grid_long / (mid * multiplier)
                and position + total_leaves + candidate <= total_long / (mid * multiplier)
            )
        return (
            position - grid_leaves - candidate >= -grid_short / (mid * multiplier)
            and position - total_leaves - candidate >= -total_short / (mid * multiplier)
        )

    def _directional_notional_caps(self) -> tuple[float, float, float, float]:
        return directional_notional_caps(
            float(self.config.initial_capital),
            grid_long_multiple=float(self.config.max_grid_long_equity_multiple),
            grid_short_multiple=float(self.config.max_grid_short_equity_multiple),
            total_long_multiple=float(self.config.max_total_long_equity_multiple),
            total_short_multiple=float(self.config.max_total_short_equity_multiple),
        )

    def _maintain_tp_orders(self, best_bid: float, best_ask: float, mid: float) -> None:
        active_keys = set(self._tp_book.keys())
        self._tp_retry_at_bbo.intersection_update(active_keys)
        self._tp_retry_blocked.intersection_update(active_keys)
        for key in active_keys:
            self._maintain_tp_order(key, best_bid, best_ask, mid)

    def _maintain_tp_order(
        self,
        key: TpKey,
        best_bid: float,
        best_ask: float,
        mid: float,
    ) -> None:
        assert self.instrument is not None
        if key in self._tp_retry_blocked:
            return
        kind, target_price, _ = key
        side = OrderSide.BUY if kind == TP_BID else OrderSide.SELL
        existing_id = self._tp_orders.get(key)
        existing = self.cache.order(existing_id) if existing_id is not None else None
        if existing is not None and existing.is_closed:
            self._detach_tp_order(existing_id)
            existing_id = None
            existing = None

        obligation = self._tp_book.quantity_for(key)
        if obligation <= 0:
            return
        available = Decimal(
            str(self._available_total_quantity(side, mid, excluded_order=existing_id)),
        )
        desired = min(obligation, available)
        if desired <= 0:
            return

        if existing is not None:
            self._tp_retry_at_bbo.discard(key)
            if existing.is_inflight or existing.is_pending_update or existing.is_pending_cancel:
                return
            if existing.price is None:
                raise RuntimeError("resting TP order is missing its limit price")
            quantity = self._validated_tp_quantity(desired, existing.price)
            # Once accepted, the order price is immutable. A later partial fill
            # of the same parent may only grow the venue order's total quantity.
            if quantity is None or quantity.raw <= existing.leaves_qty.raw:
                return
            total_quantity = self.instrument.make_qty(
                existing.filled_qty.as_decimal() + quantity.as_decimal(),
                round_down=True,
            )
            # These TP orders are NOT reduce-only; admit the complete remaining
            # replacement while excluding only the order being modified.
            if approve_tp(self, quantity, existing.price, exclude=existing_id):
                self.modify_order(existing, quantity=total_quantity, price=existing.price)
            return

        if key in self._tp_retry_at_bbo:
            desired_price = min(target_price, best_bid) if kind == TP_BID else max(target_price, best_ask)
        else:
            desired_price = target_price
        order_price = self.instrument.make_price(desired_price)
        quantity = self._validated_tp_quantity(desired, order_price)
        if quantity is not None:
            self._submit_tp_order(key, order_price, quantity)

    def _validated_tp_quantity(self, desired_qty: Decimal, price: Price) -> Quantity | None:
        assert self.instrument is not None
        try:
            quantity = round_order_quantity(
                raw_quantity=desired_qty,
                rounder=self._floor_quantity,
            )
            validate_order_minimums(
                quantity=quantity.as_double(),
                price=price.as_double(),
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
            return quantity
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="round-grid-mm-v29",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None

    def _submit_tp_order(self, key: TpKey, price: Price, quantity: Quantity) -> None:
        if not approve_tp(self, quantity, price):
            return
        kind, target_price, source_price = key
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if kind == TP_BID else OrderSide.SELL,
            quantity=quantity,
            price=price,
            time_in_force=TimeInForce.GTC,
            post_only=True,
            tags=[
                f"v32:{kind}",
                f"source:{source_price:.10f}",
                f"target:{target_price:.10f}",
            ],
        )
        self._tp_orders[key] = order.client_order_id
        self._tp_order_key_by_id[str(order.client_order_id)] = key
        self._order_kind[str(order.client_order_id)] = (kind, None)
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled) -> None:
        key = str(event.client_order_id)
        kind_and_source = self._order_kind.get(key)
        if kind_and_source is None:
            return
        kind, source_price = kind_and_source
        fill_price = event.last_px.as_double()
        fill_qty = event.last_qty.as_decimal()
        if kind == GRID_BID:
            assert source_price is not None and self.instrument is not None
            target = tp_target_price(
                kind=TP_ASK,
                fill_price=fill_price,
                distance_bps=self._tp_distance_bps(),
                price_increment=self.instrument.price_increment.as_double(),
            )
            self._tp_book.add(TP_ASK, target, source_price, fill_qty)
        elif kind == GRID_ASK:
            assert source_price is not None and self.instrument is not None
            target = tp_target_price(
                kind=TP_BID,
                fill_price=fill_price,
                distance_bps=self._tp_distance_bps(),
                price_increment=self.instrument.price_increment.as_double(),
            )
            self._tp_book.add(TP_BID, target, source_price, fill_qty)
        elif kind in (TP_BID, TP_ASK):
            tp_key = self._tp_order_key_by_id.get(key)
            if tp_key is not None:
                self._tp_book.consume_key(tp_key, fill_qty)
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_closed:
            self._on_order_terminal(event.client_order_id)
        if self._last_bbo is not None:
            self._run_policy(*self._last_bbo, int(event.ts_event))

    def on_order_canceled(self, event: OrderCanceled) -> None:
        tp_key = self._on_order_terminal(event.client_order_id)
        if tp_key is not None and self._tp_book.quantity_for(tp_key) > 0:
            self._tp_retry_at_bbo.add(tp_key)

    def on_order_expired(self, event: OrderExpired) -> None:
        tp_key = self._on_order_terminal(event.client_order_id)
        if tp_key is not None and self._tp_book.quantity_for(tp_key) > 0:
            self._tp_retry_at_bbo.add(tp_key)

    def on_order_rejected(self, event: OrderRejected) -> None:
        tp_key = self._on_order_terminal(event.client_order_id)
        if tp_key is None or self._tp_book.quantity_for(tp_key) <= 0:
            return
        if event.due_post_only:
            # Wait for the next QuoteTick so the retry uses a fresh maker BBO.
            self._tp_retry_at_bbo.add(tp_key)
            return
        self._tp_retry_blocked.add(tp_key)
        self.log.error(
            "TP rejected for non-post-only reason; automatic retry suspended",
        )

    def on_order_denied(self, event: OrderDenied) -> None:
        """Release a locally denied handle so policy can converge on a later quote.

        Nautilus emits ``OrderDenied`` before a venue submission exists. Keeping
        that client ID in a grid or TP map would strand the semantic target
        forever. Rust's canonical order manager likewise detaches a locally
        rejected handle and lets the next market observation retry it.
        """
        tp_key = self._on_order_terminal(event.client_order_id)
        if tp_key is not None and self._tp_book.quantity_for(tp_key) > 0:
            self.log.warning(
                "TP locally denied; reconsidering original target on a later quote",
            )

    def _detach_tp_order(self, client_order_id: ClientOrderId) -> TpKey | None:
        order_key = str(client_order_id)
        tp_key = self._tp_order_key_by_id.pop(order_key, None)
        if tp_key is not None and self._tp_orders.get(tp_key) == client_order_id:
            self._tp_orders.pop(tp_key, None)
        return tp_key

    def _on_order_terminal(self, client_order_id: ClientOrderId) -> TpKey | None:
        key = str(client_order_id)
        kind_and_source = self._order_kind.pop(key, None)
        if kind_and_source is None:
            return self._detach_tp_order(client_order_id)
        kind, source = kind_and_source
        if kind in (GRID_BID, GRID_ASK) and source is not None:
            if self._grid_orders[kind].get(source) == client_order_id:
                self._grid_orders[kind].pop(source, None)
            return None
        if kind in (TP_BID, TP_ASK):
            return self._detach_tp_order(client_order_id)
        return None

    def _cancel_stale(self, kind: str, targets: set[float]) -> None:
        for price, order_id in tuple(self._grid_orders[kind].items()):
            if price in targets:
                continue
            order = self.cache.order(order_id)
            if (
                order is not None
                and not order.is_closed
                and not order.is_inflight
                and not order.is_pending_cancel
            ):
                self.cancel_order(order)

    def _cancel_all_grid(self, kind: str) -> None:
        self._cancel_stale(kind, set())

    def _live_orders(self):
        return (
            *self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
            *self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _position_quantity(self) -> float:
        return sum(
            position.signed_qty
            for position in self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _opening_leaves(self, side: OrderSide, *, grid_only: bool) -> float:
        total = 0.0
        for order in self._live_orders():
            if is_reduce_only(order) or order.side != side:
                continue
            kind = self._order_kind.get(str(order.client_order_id), ("", None))[0]
            if grid_only and kind not in (GRID_BID, GRID_ASK):
                continue
            total += order.leaves_qty.as_double()
        return total

    def _reserved_opening_notional(self) -> float:
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        total = 0.0
        for order in self._live_orders():
            if is_reduce_only(order):
                continue
            if order.price is None:
                raise RuntimeError("opening strategy order is missing its limit price")
            total += order.leaves_qty.as_double() * order.price.as_double() * multiplier
        return total

    def _available_total_quantity(
        self,
        side: OrderSide,
        mid: float,
        *,
        excluded_order: ClientOrderId | None,
    ) -> float:
        assert self.instrument is not None
        position = self._position_quantity()
        leaves = 0.0
        for order in self._live_orders():
            if is_reduce_only(order) or order.side != side or order.client_order_id == excluded_order:
                continue
            leaves += order.leaves_qty.as_double()
        multiplier = float(self.instrument.multiplier)
        _, _, total_long, total_short = self._directional_notional_caps()
        if side == OrderSide.BUY:
            return max(0.0, total_long / (mid * multiplier) - position - leaves)
        return max(0.0, position + total_short / (mid * multiplier) - leaves)

    def on_stop(self) -> None:
        self._stopping = True
        self.unsubscribe_quote_ticks(self.config.instrument_id)

    def on_reset(self) -> None:
        self._grid_orders = {GRID_BID: {}, GRID_ASK: {}}
        self._order_kind.clear()
        self._tp_orders.clear()
        self._tp_order_key_by_id.clear()
        self._tp_retry_at_bbo.clear()
        self._tp_retry_blocked.clear()
        self._tp_book = TpBook()
        self._last_bbo = None
        self._vol_current_minute_index = None
        self._vol_current_minute_close = 0.0
        self._vol_last_completed_close = None
        self._vol_returns_1m.clear()
        self._decision_active = False
        self._stopping = False
