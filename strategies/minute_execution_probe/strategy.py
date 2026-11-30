from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "minute-execution-probe"


class MinuteExecutionProbeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Small, frequent maker/taker execution cycle for Demo or Paper testing."""

    instrument_id: InstrumentId
    bar_type: BarType
    maker_offset_bps: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.012


class MinuteExecutionProbe(Strategy):
    """Enter with a market order and offer a post-only maker exit every minute.

    A filled maker exit starts the next cycle on the following bar. When a
    maker exit remains unfilled for one complete bar, it is cancelled and the
    position is closed with a market order. This keeps the execution flow
    frequent while preventing a stale resting exit from carrying into a later
    cycle.

    Strategy Refactor V3: the market entry goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 0.01
    free-balance notional fraction). A position of this strategy found at start (restart)
    has no maker-exit state, so it is closed through a latch that cancels orders and
    keeps closing reduce-only until flat with nothing pending; no entry on that path.
    A maker exit that is rejected, denied or expired enters the same latch (EP-91, EP-634).
    """

    def __init__(self, config: MinuteExecutionProbeConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.maker_exit_order_id: str | None = None
        self.close_after_cancel = False
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        if self._has_own_position():
            # Restart with an own position: the maker exit state is unknown, so close it.
            self._exit_pending = True
        elif self.cache.positions_open(instrument_id=self.config.instrument_id):
            self.log.error(
                f"External position detected for {self.config.instrument_id}; "
                "close it outside this strategy before starting a new probe run",
            )
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if self._exit_pending:
            self._latch_exit()
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if not self._has_own_position():
            if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
                return
            self._submit_market_entry(bar.close.as_double())
            return

        if self.maker_exit_order_id is not None:
            self.close_after_cancel = True
            self.cancel_all_orders(self.config.instrument_id)
            return

        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._exit_pending:
            # 补偿期间的迟到成交只更新真实仓位；后续行情继续退出，不再建立 maker 单。
            return
        # 一张单在交易所可能拆成多笔成交，每笔一个 OrderFilled。按订单而不是按单笔成交处理：
        # 开仓单全部成交后才按总成交量和均价挂一张 maker 平仓单；平仓单部分成交时仍跟踪它，
        # 否则每笔都挂一张、只记住最后一张，超时只撤这一张（OKX Demo 2026-11-21，8 笔成交挂了 8 张）。
        order = self.cache.order(event.client_order_id)
        if order is not None and not order.is_closed:
            return
        if event.order_side == OrderSide.BUY:
            if order is not None:
                self._submit_maker_exit(float(order.avg_px), order.filled_qty)
            else:
                self._submit_maker_exit(event.last_px.as_double(), event.last_qty)
        elif event.order_side == OrderSide.SELL:
            self.maker_exit_order_id = None
            self.close_after_cancel = False

    def on_order_canceled(self, event) -> None:
        if str(event.client_order_id) != self.maker_exit_order_id:
            return
        self.maker_exit_order_id = None
        if self.close_after_cancel and self._has_own_position():
            self.close_after_cancel = False
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_order_denied(self, event) -> None:
        # 预提交拒绝没有可撤的委托，与交易所拒单使用相同的退出补偿。
        self.on_order_rejected(event)

    def on_order_expired(self, event) -> None:
        # EP-634：过期的 maker 退出单同样不再挂在交易所，按拒单补偿退出；
        # 否则 maker_exit_order_id 一直指向失效订单，后续每根 K 线只空撤单。
        self.on_order_rejected(event)

    def on_order_rejected(self, event) -> None:
        """Treat a rejected maker exit as an exit failure, not a live order.

        A post-only rejection produces no cancellable order. Clear the stale
        client ID and use the same latched reduce-only close path as a cancel
        followed by a failed maker exit, so the strategy cannot loop on empty
        cancels or start another entry while the position remains open.
        """
        if str(event.client_order_id) != self.maker_exit_order_id:
            return
        self.maker_exit_order_id = None
        self.close_after_cancel = False
        self._exit_pending = True
        self._latch_exit()

    def _submit_market_entry(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _submit_maker_exit(self, entry_price: float, quantity) -> None:
        assert self.instrument is not None
        exit_price = self.instrument.make_price(
            entry_price * (1.0 + self.config.maker_offset_bps / 10_000.0),
        )
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            price=exit_price,
            post_only=True,
            reduce_only=True,
        )
        self.maker_exit_order_id = str(order.client_order_id)
        self.submit_order(order)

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

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.maker_exit_order_id = None
        self.close_after_cancel = False
        # 先等提交中的订单落定，避免旧开仓迟到成交或重复提交平仓。
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return True
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if orders:
            for order in orders:
                # 已在执行的市价减仓单不能被下一根行情撤掉。
                if not (order.is_reduce_only and order.order_type == OrderType.MARKET):
                    self.cancel_order(order)
            return True
        if self._has_own_position():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        self._exit_pending = False
        return False

    def _has_own_position(self) -> bool:
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        if self._has_own_position():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
