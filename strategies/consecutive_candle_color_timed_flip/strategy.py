from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


class ConsecutiveCandleColorTimedFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    num_candles_to_check: PositiveInt = 5
    num_candles_to_exit: PositiveInt = 2
    inverse_logic: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 10


class ConsecutiveCandleColorTimedFlip(Strategy):
    """Consecutive same-color candle entry with timed bar exit and inverse mode.

    FMZ index 4742 (Last-N-Candle-Reverse-Logic-Strategy.md). Long when the last
    ``num_candles_to_check`` bars are all green (close > open); short when all red.
    ``inverse_logic`` flips the side. Close after ``num_candles_to_exit`` bars from
    entry. Pine typo ``strategy.entry("Short", strategy.long)`` corrected to short.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: ConsecutiveCandleColorTimedFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._consecutive_green = 0
        self._consecutive_red = 0
        self._bars_since_entry = 0
        self._tracked_side = 0
        self._pending_target = 0
        self._sizing_blocked_target = 0
        self._exit_pending = False
        self._reversal_closing = False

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
        signals = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        actual_side = 1 if is_long else -1 if is_short else 0
        if actual_side != self._tracked_side:
            # 计时从实际持仓出现开始，提交开仓单不视为已成交。
            self._tracked_side = actual_side
            self._bars_since_entry = 0
        if actual_side and not self._exit_pending:
            self._bars_since_entry += 1
            if self._bars_since_entry >= int(self.config.num_candles_to_exit):
                self._exit_pending = True
                self._pending_target = 0
        if self._exit_pending:
            if not actual_side and not self._pending_orders():
                self._exit_pending = False
                return
            self._rebalance(0, close)
            return
        if signals is not None:
            if signals["enter_long"]:
                if self._sizing_blocked_target != 1:
                    self._sizing_blocked_target = 0
                    self._pending_target = 1
            elif signals["enter_short"]:
                if self._sizing_blocked_target != -1:
                    self._sizing_blocked_target = 0
                    self._pending_target = -1
            else:
                self._sizing_blocked_target = 0
        if self._pending_target:
            self._rebalance(self._pending_target, close)

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
        """计时退出与反手均等待真实空仓；只撤冲突的开仓单。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            conflict = side is None or order.side != side or (desired == 1 and is_short) or (desired == -1 and is_long)
            if conflict and not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if desired == 0:
            if (is_long or is_short) and not pending:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            if self._reversal_closing:
                # 最新目标恢复当前方向时撤销本策略发起的反手平仓。
                for order in pending:
                    if order.is_reduce_only and not order.is_pending_cancel:
                        self.cancel_order(order)
                if pending:
                    return
                self._reversal_closing = False
            self._pending_target = 0
            return
        if pending:
            return
        if is_long or is_short:
            self._reversal_closing = True
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._reversal_closing = False
        if not self._enter(side, price):
            # 共享 sizing 已返回确定性拒绝；同一信号不得逐根自动重试。
            self._sizing_blocked_target = desired
            self._pending_target = 0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        is_green = close > open_px
        is_red = close < open_px

        if is_green:
            self._consecutive_green += 1
            self._consecutive_red = 0
        elif is_red:
            self._consecutive_red += 1
            self._consecutive_green = 0
        else:
            self._consecutive_green = 0
            self._consecutive_red = 0

        n_check = int(self.config.num_candles_to_check)
        last_n_green = self._consecutive_green >= n_check
        last_n_red = self._consecutive_red >= n_check
        inverse = self.config.inverse_logic

        enter_long = last_n_green and not inverse
        enter_short = last_n_red and not inverse
        if last_n_green and inverse:
            enter_short = True
        if last_n_red and inverse:
            enter_long = True

        if not trade:
            return None
        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """按当前权益和实际未平仓、未成交开仓预留计算 V3 开仓量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="consecutive-candle-color-timed-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="consecutive-candle-color-timed-flip", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._consecutive_green = 0
        self._consecutive_red = 0
        self._bars_since_entry = 0
        self._tracked_side = 0
        self._pending_target = 0
        self._sizing_blocked_target = 0
        self._exit_pending = False
        self._reversal_closing = False
