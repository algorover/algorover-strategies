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


class CloseSmaPctGapStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 14
    buy_zone: PositiveFloat = 0.03
    sell_zone: PositiveFloat = 0.54
    reverse: bool = False
    warmup_days: PositiveInt = 20


class CloseSmaPctGapStanceFlip(Strategy):
    """Close-to-SMA percent-gap sticky stance flip.

    FMZ index 5067 (移动平均线百分比反转策略Moving-Average-Percentage-Reversal-Strategy.md).
    Executable Pine: ``nRes = abs(close - sma(close,14)) * 100 / close``; sticky
    ``pos=1`` when ``nRes < BuyZone`` (0.03), ``pos=-1`` when ``nRes > SellZone``
    (0.54); optional ``reverse`` swaps sides. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: CloseSmaPctGapStanceFlipConfig) -> None:
        super().__init__(config)
        if config.buy_zone >= config.sell_zone:
            raise ValueError("buy_zone must be below sell_zone")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.sma_length))
        self._pos = 0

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        possig = self._advance(bar.close.as_double(), trade=True)
        if possig is None or self._has_pending(possig):
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if possig == 1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return  # 先等旧仓成交，下一根再按实际空仓计算开仓量。
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif possig == -1:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, close: float, *, trade: bool) -> int | None:
        self._closes.append(close)
        if len(self._closes) < int(self.config.sma_length):
            return None
        sma = sum(self._closes) / len(self._closes)
        if close <= 0.0:
            return None
        n_res = abs(close - sma) * 100.0 / close
        if n_res < float(self.config.buy_zone):
            self._pos = 1
        elif n_res > float(self.config.sell_zone):
            self._pos = -1
        possig = self._pos
        if self.config.reverse:
            if possig == 1:
                possig = -1
            elif possig == -1:
                possig = 1
        if not trade:
            return None
        return possig

    def _has_pending(self, target: int | None = None) -> bool:
        """仅撤销与当前 stance 冲突的开仓单；平仓单继续等待成交。"""
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        side = OrderSide.BUY if target == 1 else OrderSide.SELL if target == -1 else None
        opposite = (target == 1 and self.portfolio.is_net_short(trade_id)) or (target == -1 and self.portfolio.is_net_long(trade_id))
        for order in pending:
            if order.is_reduce_only:
                continue
            if (side is None or order.side != side or opposite) and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
            emit_order_sizing_rejection(strategy_slug="close-sma-pct-gap-stance-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="close-sma-pct-gap-stance-flip", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
        })
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._pos = 0
