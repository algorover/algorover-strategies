from __future__ import annotations

from nautilus_trader.model.enums import LiquiditySide, OrderSide, OrderType, TriggerType
from .constants import (
    ENTRY_DEADLINE_ALERT as _ENTRY_DEADLINE_ALERT,
    TIME_LIMIT_ALERT as _TIME_LIMIT_ALERT,
    TARGET_CHECK_INTERVAL_NS as _TARGET_CHECK_INTERVAL_NS,
    TP_BACKUP_BUFFER as _TP_BACKUP_BUFFER,
    LIQUIDATED_EQUITY_FRACTION as _LIQUIDATED_EQUITY_FRACTION,
)

class RiskMixin:
    def _place_exit_orders(self) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions or self._target_equity is None or self._baseline is None:
            return
        position = positions[0]
        quantity = position.quantity
        direction = 1 if position.signed_qty > 0 else -1
        entry = position.avg_px_open
        pre_equity = self._pre_entry_equity if self._pre_entry_equity is not None else self._baseline
        size = quantity.as_double() * float(self.instrument.multiplier)
        self._exit_basis = (direction, size, entry, pre_equity, self._entry_fees)
        self.log.info(
            f"Entry complete: {'long' if direction > 0 else 'short'} {quantity} at "
            f"{entry:.{self.instrument.price_precision}f}, entry fees {self._entry_fees:.2f}",
        )
        if self.config.take_profit_limit:
            self._place_take_profit_limit(quantity)
        else:
            self._place_take_profit_trigger(quantity)
        if self._halted:
            return
        if self.config.stop_out_equity_pct > 0:
            stop_equity = self._baseline * self.config.stop_out_equity_pct / 100.0
            stop_price = self._exit_price(stop_equity, self._fee_rate(maker=False), profit=False)
            if stop_price is not None:
                order = self.order_factory.stop_market(
                    instrument_id=self.config.instrument_id,
                    order_side=self._exit_side(),
                    quantity=quantity,
                    trigger_price=self.instrument.make_price(stop_price),
                    trigger_type=TriggerType.LAST_PRICE,
                    reduce_only=True,
                )
                self._exit_orders[order.client_order_id] = "stop-out"
                self.submit_order(order)
                self.log.info(
                    f"Stop-out order resting at {order.trigger_price} "
                    f"(account at {self.config.stop_out_equity_pct:g}% of baseline)",
                )


    def _place_take_profit_limit(self, quantity) -> None:
        assert self.instrument is not None and self._target_equity is not None
        price = self._exit_price(self._target_equity, self._fee_rate(maker=True), profit=True)
        if price is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=self._exit_side(),
            quantity=quantity,
            price=self.instrument.make_price(price),
            reduce_only=True,
        )
        self._exit_orders[order.client_order_id] = "take profit"
        self._tp_order_id = order.client_order_id
        self._tp_price = order.price.as_double()
        self.submit_order(order)
        self.log.info(
            f"Take-profit limit order resting at {order.price} (maker, account +{self.config.take_profit_pct:g}%)",
        )


    def _place_take_profit_trigger(self, quantity) -> None:
        assert self.instrument is not None
        if quantity is None or self._target_equity is None:
            return
        price = self._exit_price(self._target_equity, self._fee_rate(maker=False), profit=True)
        if price is None:
            return
        order = self.order_factory.market_if_touched(
            instrument_id=self.config.instrument_id,
            order_side=self._exit_side(),
            quantity=quantity,
            trigger_price=self.instrument.make_price(price),
            trigger_type=TriggerType.LAST_PRICE,
            reduce_only=True,
        )
        self._exit_orders[order.client_order_id] = "take profit"
        self._tp_order_id = order.client_order_id
        self._tp_price = order.trigger_price.as_double()
        self.submit_order(order)
        self.log.info(f"Take-profit order resting at {order.trigger_price} (account +{self.config.take_profit_pct:g}%)")


    def _exit_price(self, target: float, exit_fee: float, *, profit: bool) -> float | None:
        if self._exit_basis is None:
            return None
        direction, size, entry, pre_equity, entry_fees = self._exit_basis
        price = self._price_for_equity(target, direction, size, entry, pre_equity, entry_fees, exit_fee)
        if price is None or price <= 0:
            return None
        beyond = (price - entry) * direction
        if (profit and beyond <= 0) or (not profit and beyond >= 0):
            return None
        return price


    @staticmethod
    def _price_for_equity(target: float, direction: int, size: float, entry: float, pre_equity: float,
                          entry_fees: float, exit_fee: float) -> float | None:
        if size <= 0:
            return None
        if direction > 0:
            return (target - pre_equity + entry_fees + size * entry) / (size * (1.0 - exit_fee))
        return (pre_equity - entry_fees + size * entry - target) / (size * (1.0 + exit_fee))


    def _cancel_exit_orders(self) -> None:
        for client_order_id in list(self._exit_orders):
            order = self.cache.order(client_order_id)
            if order is not None and order.is_open:
                self.cancel_order(order)
        self._exit_orders.clear()
        self._tp_order_id = None
        self._tp_price = None


    def _check_equity(self, *, force: bool) -> bool:
        if self._halted:
            return True
        if self._target_equity is None:
            return False
        now = self.clock.timestamp_ns()
        if not force and now - self._last_target_check_ns < _TARGET_CHECK_INTERVAL_NS:
            return False
        self._last_target_check_ns = now
        price = self._mark_price()
        equity = self._equity(price)
        if equity is None:
            return False
        if equity < self.config.minimum_account_balance:
            self._finish("Account equity is below minimum_account_balance")
            return True
        if self._baseline and self.config.stop_out_equity_pct > 0 and equity <= self._baseline * self.config.stop_out_equity_pct / 100.0:
            self._finish("Account stop-out threshold reached")
            return True
        if self._entered and self._baseline and equity <= self._baseline * _LIQUIDATED_EQUITY_FRACTION:
            self._finish(
                f"Account equity {equity:.2f} fell below {_LIQUIDATED_EQUITY_FRACTION:.0%} of the baseline "
                f"{self._baseline:.2f} (liquidated)",
            )
            return True
        if equity < self._target_equity:
            return False
        if self._take_profit_limit_working():
            assert self._tp_price is not None
            if price is None or (price - self._tp_price) * self._exit_direction() < self._tp_price * _TP_BACKUP_BUFFER:
                return False
            self._finish(
                f"Take-profit limit at {self._tp_price:g} has not filled with the price {price:g} already "
                f"{_TP_BACKUP_BUFFER:.1%} beyond it; closing at market (equity {equity:.2f})",
            )
            return True
        self._finish(
            f"Take profit reached: equity {equity:.2f} >= {self._target_equity:.2f} "
            f"(+{self.config.take_profit_pct:g}% of {self._baseline:.2f})",
        )
        return True


    def _on_time_limit(self, event) -> None:
        if self._halted:
            return
        self._finish(
            f"Time limit of {self.config.time_limit_hours}h reached without the +{self.config.take_profit_pct:g}% "
            f"target (equity change {self._equity_change()})",
        )


    def _finish(self, reason: str) -> None:
        self._halted = True
        self._cancel_timers()
        self.log.warning(f"{reason}; closing everything, no further trades in this run")
        self._exit_orders.clear()
        self._tp_order_id = None
        self.cancel_all_orders(self.config.instrument_id)
        if self._own_quantity() != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)


    def _cancel_timers(self) -> None:
        for name in (_TIME_LIMIT_ALERT, _ENTRY_DEADLINE_ALERT):
            if name in self.clock.timer_names:
                self.clock.cancel_timer(name)


    def _equity_change(self) -> str:
        equity = self._equity(self._mark_price())
        if equity is None or not self._baseline:
            return "unknown"
        return f"{(equity / self._baseline - 1.0) * 100:+.1f}%"


    def _exit_direction(self) -> int:
        return self._exit_basis[0] if self._exit_basis is not None else 0


    def _exit_side(self) -> OrderSide:
        return OrderSide.SELL if self._exit_direction() > 0 else OrderSide.BUY


    def _take_profit_limit_working(self) -> bool:
        if self._tp_order_id is None:
            return False
        order = self.cache.order(self._tp_order_id)
        return order is not None and order.order_type == OrderType.LIMIT and (order.is_open or order.is_inflight)


    def _tradable(self, quantity, price: float | None, *, quiet: bool = False) -> bool:
        assert self.instrument is not None
        min_quantity = self.instrument.min_quantity
        if quantity.as_double() <= 0 or (min_quantity is not None and quantity < min_quantity):
            if not quiet:
                self.log.warning(f"Order quantity {quantity} is below the instrument minimum")
            return False
        min_notional = self.instrument.min_notional
        notional = quantity.as_double() * (price or 0.0) * float(self.instrument.multiplier)
        if price is not None and min_notional is not None and notional < min_notional.as_double():
            if not quiet:
                self.log.warning(f"Order notional is below the instrument minimum {min_notional}")
            return False
        return True


    def _fee_rate(self, *, maker: bool) -> float:
        assert self.instrument is not None
        if maker:
            return float(self.instrument.maker_fee)
        return float(self.instrument.taker_fee)


    def _commission(self, event) -> float:
        assert self.instrument is not None
        settlement = getattr(self.instrument, "settlement_currency", None) or self.instrument.quote_currency
        commission = event.commission
        if commission is not None and commission.currency == settlement:
            return commission.as_double()
        notional = event.last_qty.as_double() * event.last_px.as_double() * float(self.instrument.multiplier)
        return notional * self._fee_rate(maker=event.liquidity_side == LiquiditySide.MAKER)
