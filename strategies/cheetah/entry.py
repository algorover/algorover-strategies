from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from nautilus_trader.model.enums import LiquiditySide, OrderSide, OrderType
from .sizing import opening_quantity
from .constants import (
    ENTRY_DEADLINE_ALERT as _ENTRY_DEADLINE_ALERT,
    TIME_LIMIT_ALERT as _TIME_LIMIT_ALERT,
    MAX_ENTRY_POSTS as _MAX_ENTRY_POSTS,
)

class EntryMixin:
    def _open(self, direction: int, price: float) -> None:
        assert self.instrument is not None
        equity = self._equity(price)
        if equity is None or equity <= 0:
            self._warn_once("equity", "Account equity is unavailable; skipping the opening order")
            return
        if equity < self.config.minimum_account_balance:
            self._warn_once("minimum_balance", "Account equity is below minimum_account_balance")
            return
        quantity = opening_quantity(self, price)
        if quantity is None:
            return
        self._entry_side = direction
        self._entry_target = quantity
        self._entry_orders = set()
        self._seen_fills = set()
        self._entry_filled = Decimal(0)
        self._exit_reason = None
        self._entry_posts = 0
        self._entry_fees = 0.0
        self._entry_complete = False
        self._entry_deadline_passed = self.config.entry_post_only_seconds == 0
        self._pre_entry_equity = equity
        self.log.info(
            f"Opening {'long' if direction > 0 else 'short'} {quantity} at ~{price:g} "
            f"(notional ~{quantity.as_double() * price * float(self.instrument.multiplier):.2f}, equity {equity:.2f})",
        )
        if self._entry_deadline_passed:
            self._submit_market_entry(quantity)
            return
        if _ENTRY_DEADLINE_ALERT in self.clock.timer_names:
            self.clock.cancel_timer(_ENTRY_DEADLINE_ALERT)
        deadline = self.clock.utc_now() + timedelta(seconds=self.config.entry_post_only_seconds)
        self.clock.set_time_alert(_ENTRY_DEADLINE_ALERT, deadline, callback=self._on_entry_deadline)
        self._post_entry(quantity)


    def _post_entry(self, quantity) -> None:
        price = self._passive_price(self._entry_side)
        if price is None or self._entry_posts >= _MAX_ENTRY_POSTS:
            self._submit_market_entry(quantity)
            return
        quantity = opening_quantity(self, price.as_double(), requested=quantity)
        if quantity is None:
            self._finish("Opening preflight rejected")
            return
        self._entry_posts += 1
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if self._entry_side > 0 else OrderSide.SELL,
            quantity=quantity,
            price=price,
            post_only=True,
        )
        self._entry_orders.add(order.client_order_id)
        self._entry_order_id = order.client_order_id
        if self._entry_posts == 1:
            self.log.info(
                f"Maker entry order resting at {price} for up to {self.config.entry_post_only_seconds}s; "
                "whatever has not filled then goes in at market",
            )
        self.submit_order(order)


    def _submit_market_entry(self, quantity) -> None:
        price = self._mark_price()
        quantity = None if price is None else opening_quantity(self, price, requested=quantity)
        if quantity is None:
            self._finish("Opening preflight rejected")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if self._entry_side > 0 else OrderSide.SELL,
            quantity=quantity,
        )
        self._entry_orders.add(order.client_order_id)
        self._entry_order_id = order.client_order_id
        if self._entry_posts:
            self.log.info(f"Entering the remaining {quantity} at market")
        self.submit_order(order)


    def _on_entry_deadline(self, event) -> None:
        self._entry_deadline_passed = True
        if self._halted or self._entry_complete or self._entry_target is None:
            return
        order = self.cache.order(self._entry_order_id) if self._entry_order_id is not None else None
        if order is None or order.is_closed:
            self._continue_entry()
            return
        if order.order_type != OrderType.LIMIT:
            return
        self.log.info(
            f"Maker entry has {abs(self._own_quantity()):g} of {self._entry_target} filled after "
            f"{self.config.entry_post_only_seconds}s; cancelling the rest",
        )
        if order.is_open:
            self.cancel_order(order)


    def _continue_entry(self) -> None:
        if self._halted or self._entry_complete or self._entry_target is None:
            return
        if not self._entry_reconciled():
            return
        self._entry_order_id = None
        remaining = self._remaining_entry_quantity()
        if remaining is None:
            self._complete_entry()
        elif self._entry_deadline_passed:
            self._submit_market_entry(remaining)
        else:
            self._post_entry(remaining)


    def _remaining_entry_quantity(self):
        assert self.instrument is not None and self._entry_target is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        filled = sum((position.quantity.as_decimal() for position in positions), Decimal(0))
        remaining = self._entry_target.as_decimal() - filled
        if remaining <= 0:
            return None
        quantity = self.instrument.make_qty(float(remaining), round_down=True)
        return quantity if self._tradable(quantity, self._mark_price(), quiet=True) else None


    def _complete_entry(self) -> None:
        if self._entry_complete:
            return
        self._entry_complete = True
        self._entry_order_id = None
        if _ENTRY_DEADLINE_ALERT in self.clock.timer_names:
            self.clock.cancel_timer(_ENTRY_DEADLINE_ALERT)
        if self._own_quantity() != 0:
            self._place_exit_orders()


    def _abandon_entry(self) -> None:
        if self._own_quantity() != 0:
            self._complete_entry()
            return
        if _ENTRY_DEADLINE_ALERT in self.clock.timer_names:
            self.clock.cancel_timer(_ENTRY_DEADLINE_ALERT)
        self._entry_order_id = None
        self._entry_target = None


    def on_order_accepted(self, event) -> None:
        if event.client_order_id != self._entry_order_id or not self._entry_deadline_passed or self._entry_complete:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.order_type == OrderType.LIMIT and order.is_open:
            self.cancel_order(order)


    def on_order_filled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        liquidity = "maker" if event.liquidity_side == LiquiditySide.MAKER else "taker"
        if event.client_order_id in self._exit_orders:
            role = self._exit_orders[event.client_order_id]
            self._exit_reason = role
            self.log.info(f"{role.capitalize()} fill {event.last_qty} at {event.last_px} ({liquidity})")
            return
        if event.client_order_id not in self._entry_orders:
            return
        fill_key = (str(event.client_order_id), str(event.trade_id))
        if fill_key in self._seen_fills:
            return
        self._seen_fills.add(fill_key)
        self._entry_filled += event.last_qty.as_decimal()
        if self._halted:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        fee = self._commission(event)
        self._entry_fees += fee
        self.log.info(f"Entry fill {event.last_qty} at {event.last_px} ({liquidity}, fee {fee:.4f})")
        order = self.cache.order(event.client_order_id)
        if event.client_order_id == self._entry_order_id and order is not None and order.is_closed:
            self._continue_entry()


    def on_position_opened(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._halted:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._continue_entry()
        if self._halted or self._entered:
            return
        self._entered = True
        if self.config.time_limit_hours > 0:
            deadline = self.clock.utc_now() + timedelta(hours=self.config.time_limit_hours)
            self.clock.set_time_alert(_TIME_LIMIT_ALERT, deadline, callback=self._on_time_limit)
            self.log.info(f"Attempt started; time limit at {deadline:%Y-%m-%d %H:%M} UTC")


    def on_position_changed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._halted:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        else:
            self._continue_entry()


    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._halted:
            return
        if self.config.lock_direction or self._exit_reason == "stop-out":
            reason = self._exit_reason
            if reason == "take profit":
                message = f"Take-profit order filled (equity change {self._equity_change()})"
            elif reason == "stop-out":
                message = f"Stop-out order filled (equity change {self._equity_change()})"
            else:
                message = f"Position closed outside the strategy (liquidation or manual close), equity change {self._equity_change()}"
            self._finish(message)
            return
        self._cancel_exit_orders()
        self._closing = False
        self._act()


    def on_order_rejected(self, event) -> None:
        if event.client_order_id in self._entry_orders or event.client_order_id in self._exit_orders:
            self._finish("Order rejected; no automatic replacement; Runtime reconciliation required")


    def on_order_expired(self, event) -> None:
        if event.client_order_id == self._entry_order_id:
            self._continue_entry()


    def on_order_canceled(self, event) -> None:
        if event.client_order_id == self._entry_order_id:
            self._continue_entry()
            return
        if event.client_order_id in self._exit_orders and not self._halted:
            role = self._exit_orders.pop(event.client_order_id)
            if event.client_order_id == self._tp_order_id:
                self._tp_order_id = None
                self._tp_price = None
            self.log.warning(
                f"{role.capitalize()} order was cancelled outside the strategy; "
                "the account-level checks and the time limit still apply",
            )


    def on_order_denied(self, event) -> None:
        if event.client_order_id in self._entry_orders or event.client_order_id in self._exit_orders:
            self._finish("Order denied; no automatic replacement")


    def on_order_cancel_rejected(self, event) -> None:
        if event.client_order_id in self._entry_orders or event.client_order_id in self._exit_orders:
            self._halted = True
            self.log.error("Cancellation outcome needs Runtime reconciliation; no replacement submitted")


    def _entry_reconciled(self) -> bool:
        reported_filled = Decimal(0)
        for ident in self._entry_orders:
            order = self.cache.order(ident)
            if order is None or not order.is_closed:
                return False
            reported_filled += order.filled_qty.as_decimal()
        return (reported_filled == self._entry_filled
                and Decimal(str(abs(self._own_quantity()))) == self._entry_filled)


    def _has_pending_entry(self) -> bool:
        if self._entry_target is not None and not self._entry_complete and not self._entry_reconciled():
            return True
        orders = list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
        orders += list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
        return any(order.client_order_id not in self._exit_orders for order in orders)
