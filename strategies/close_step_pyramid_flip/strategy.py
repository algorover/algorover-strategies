from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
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


class CloseStepPyramidFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pyramid_legs: PositiveInt = 4
    warmup_days: PositiveInt = 90


class CloseStepPyramidFlip(Strategy):
    """Stepwise pyramid on consecutive higher/lower closes.

    FMZ index 5535 (逐步加仓均线突破策略Stepwise-Pyramiding-Moving-Average-Breakout-Strategy.md).
    Executable Pine compares ``close`` to ``close[1]`` for direction, pyramids up to
    ``mul_input`` (default 4) same-direction legs, then closes all when full and the
    same signal repeats. Source ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance
    has no 3h kline).
    """

    def __init__(self, config: CloseStepPyramidFlipConfig) -> None:
        super().__init__(config)
        if config.pyramid_legs > 5:
            raise ValueError("pyramid_legs must be <= 5")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_close: float | None = None
        self._open_legs = 0
        self._exit_requested = False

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
        long_signal, short_signal = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        max_legs = int(self.config.pyramid_legs)
        self._exit_requested = self._exit_requested or (
            (is_long and long_signal or is_short and short_signal) and self._open_legs >= max_legs
        )
        target = 0 if self._exit_requested else 1 if long_signal else -1 if short_signal else None
        if self._has_pending(target):
            return
        if not is_long and not is_short:
            self._exit_requested = False
            self._open_legs = 0

        if is_long and self._exit_requested:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and self._exit_requested:
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if not is_long and not is_short:
            if long_signal:
                if self._open_leg(OrderSide.BUY, bar.close.as_double()):
                    self._open_legs = 1
            elif short_signal:
                if self._open_leg(OrderSide.SELL, bar.close.as_double()):
                    self._open_legs = 1
            return

        if is_long and long_signal and self._open_legs < max_legs:
            if self._open_leg(OrderSide.BUY, bar.close.as_double()):
                self._open_legs += 1
        elif is_short and short_signal and self._open_legs < max_legs:
            if self._open_leg(OrderSide.SELL, bar.close.as_double()):
                self._open_legs += 1

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        long_signal = short_signal = False
        if trade and self._previous_close is not None:
            if close > self._previous_close:
                long_signal = True
            elif close < self._previous_close:
                short_signal = True
        self._previous_close = close
        return long_signal, short_signal

    def _has_pending(self, target: int | None = None) -> bool:
        """金字塔满腿退出先撤残余开仓，异步完成后按真实仓位平仓。"""
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        side = OrderSide.BUY if target == 1 else OrderSide.SELL if target == -1 else None
        for order in pending:
            if order.is_reduce_only:
                continue
            if target is not None and (side is None or order.side != side) and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def _open_leg(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))
        return True

    def _qty(self, price: float):
        """通过共享 V3 sizing 计算开仓量；平仓路径继续使用实际持仓量。"""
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
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="close-step-pyramid-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="close-step-pyramid-flip", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
        })
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._previous_close = None
        self._open_legs = 0
        self._exit_requested = False
