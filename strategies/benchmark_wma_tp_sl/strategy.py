from __future__ import annotations

from collections import deque
from datetime import timedelta
from types import SimpleNamespace

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def wma_last(values: list[float], period: int) -> float | None:
    if len(values) < period or period <= 0:
        return None
    window = values[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(v * w for v, w in zip(window, weights, strict=False)) / denom


def is_rising(values: list[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    for i in range(length):
        if values[-(i + 1)] <= values[-(i + 2)]:
            return False
    return True


def is_falling(values: list[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    for i in range(length):
        if values[-(i + 1)] >= values[-(i + 2)]:
            return False
    return True


def hlc3(high: float, low: float, close: float) -> float:
    return (high + low + close) / 3.0


class BenchmarkWmaTpSlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    support_instrument_id: InstrumentId
    support_bar_type: BarType
    trade_instrument_id: InstrumentId
    trade_bar_type: BarType
    support_length: PositiveInt = 200
    rising_length: PositiveInt = 5
    take_profit_long: PositiveFloat = 0.2
    take_profit_short: PositiveFloat = 0.15
    stop_loss_long: PositiveFloat = 0.1
    stop_loss_short: PositiveFloat = 0.04
    max_total_exposure_fraction: PositiveFloat = 0.3
    warmup_days: PositiveInt = 250


class BenchmarkWmaTpSl(Strategy):
    """Benchmark WMA trend with TP/SL on support price.

    FMZ index 3105 (基于华尔街捕鼠光环指标的加密货币看涨看跌策略
    Correlation-based-Bullish-Bearish-Crypto-Trading-Strategy-Based-on-Wall-Street-CCI-Index.md).
    Pine fetches correlated BTC hlc3 WMA(200); long when WMA rising 5 bars and flat/short;
    short entry only when already long (Pine ``strategy.position_size > 0``). TP/SL
    measured on support ticker from entry snapshot. Dual-instrument: BTC signal, ETH trade.
    Chart TF 1d per Pine backtest period.

    Changelog 2026-08-13: close long before short hedge entry; refresh position before TP/SL.
    """

    def __init__(self, config: BenchmarkWmaTpSlConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.trade_instrument: Instrument | None = None
        self._support_hlc3: deque[float] = deque(maxlen=int(config.support_length) + 8)
        self._wma_history: deque[float] = deque(maxlen=int(config.rising_length) + 4)
        self._last_support_price = 0.0
        self._support_long_price = 0.0
        self._support_short_price = 0.0
        self._last_trade_close = 0.0
        self._pending_reversal_side: OrderSide | None = None

    def on_start(self) -> None:
        self.trade_instrument = self.cache.instrument(self.config.trade_instrument_id)
        if self.trade_instrument is None:
            self.log.error("Trade instrument unavailable")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.support_bar_type, start=start)
        self.request_bars(self.config.trade_bar_type, start=start)
        self.subscribe_bars(self.config.support_bar_type)
        self.subscribe_bars(self.config.trade_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.support_bar_type:
            self._update_support(bar=data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.support_bar_type:
            self._on_support_bar(bar)
        elif bar.bar_type == self.config.trade_bar_type:
            self._on_trade_bar(bar)

    def _update_support(self, bar: Bar) -> float:
        price = hlc3(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._support_hlc3.append(price)
        self._last_support_price = price
        wma = wma_last(list(self._support_hlc3), int(self.config.support_length))
        if wma is not None:
            self._wma_history.append(wma)
        return price

    def _on_support_bar(self, bar: Bar) -> None:
        if self.trade_instrument is None or self._has_pending():
            return
        price = self._update_support(bar)
        if len(self._wma_history) < int(self.config.rising_length) + 1:
            return

        wma_values = list(self._wma_history)
        trade_id = self.config.trade_instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if self._pending_reversal_side is not None:
            if self.portfolio.is_flat(trade_id) and self._enter(self._pending_reversal_side):
                self._pending_reversal_side = None
            return

        if is_long:
            self._support_long_price = self._support_long_price or price
        if is_short:
            self._support_short_price = self._support_short_price or price

        long_condition = is_rising(wma_values, int(self.config.rising_length)) and not is_long
        short_condition = is_falling(wma_values, int(self.config.rising_length)) and is_long

        if long_condition:
            self._support_long_price = price
            self._support_short_price = 0.0
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._pending_reversal_side = OrderSide.BUY
                return
            if not self.portfolio.is_net_long(trade_id):
                self._enter(OrderSide.BUY)
        elif short_condition:
            self._support_short_price = price
            self._support_long_price = 0.0
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._pending_reversal_side = OrderSide.SELL
                return
            if not self.portfolio.is_net_short(trade_id):
                self._enter(OrderSide.SELL)

        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        self._check_exits(price, is_long, is_short)

    def _check_exits(self, support_price: float, is_long: bool, is_short: bool) -> None:
        trade_id = self.config.trade_instrument_id
        if is_long and self._support_long_price > 0.0:
            ref = self._support_long_price
            if (
                float(self.config.take_profit_long) > 0.0
                and support_price > ref * (1.0 + float(self.config.take_profit_long))
            ) or (
                float(self.config.stop_loss_long) > 0.0
                and support_price < ref * (1.0 - float(self.config.stop_loss_long))
            ):
                self.close_all_positions(trade_id, reduce_only=True)
                self._support_long_price = 0.0
        elif is_short and self._support_short_price > 0.0:
            ref = self._support_short_price
            if (
                float(self.config.take_profit_short) > 0.0
                and support_price > ref * (1.0 + float(self.config.take_profit_short))
            ) or (
                float(self.config.stop_loss_short) > 0.0
                and support_price < ref * (1.0 - float(self.config.stop_loss_short))
            ):
                self.close_all_positions(trade_id, reduce_only=True)
                self._support_short_price = 0.0

    def _on_trade_bar(self, bar: Bar) -> None:
        self._last_trade_close = bar.close.as_double()

    def _enter(self, side: OrderSide) -> bool:
        price = self._last_trade_close
        if price <= 0.0:
            return False
        quantity = self._qty(bar_price=price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.trade_instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _has_pending(self) -> bool:
        trade_id = self.config.trade_instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _qty(self, bar_price: float):
        assert self.trade_instrument is not None
        if bar_price <= 0.0:
            return None
        snapshot_strategy = SimpleNamespace(
            config=SimpleNamespace(
                initial_capital=self.config.initial_capital,
                instrument_id=self.config.trade_instrument_id,
            ),
            portfolio=self.portfolio,
            cache=self.cache,
            id=self.id,
        )
        try:
            equity, gross, reserved = sizing_snapshot(snapshot_strategy, bar_price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=bar_price,
                contract_multiplier=float(self.trade_instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.trade_instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=bar_price,
                contract_multiplier=float(self.trade_instrument.multiplier),
                min_quantity=(
                    self.trade_instrument.min_quantity.as_double()
                    if self.trade_instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.trade_instrument.min_notional.as_double()
                    if self.trade_instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="benchmark-wma-tp-sl",
                error=exc,
                instrument_id=str(self.config.trade_instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="benchmark-wma-tp-sl",
            instrument_id=str(self.config.trade_instrument_id),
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
        for instrument_id in (self.config.support_instrument_id, self.config.trade_instrument_id):
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.support_bar_type)
        self.unsubscribe_bars(self.config.trade_bar_type)

    def on_reset(self) -> None:
        self._support_hlc3.clear()
        self._wma_history.clear()
        self._last_support_price = 0.0
        self._support_long_price = 0.0
        self._support_short_price = 0.0
        self._last_trade_close = 0.0
        self._pending_reversal_side = None
