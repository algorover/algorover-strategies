# 原始逻辑作者：TraderHalai。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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

STRATEGY_SLUG = "strategy-backtest-display-statistics-traderhalai"


class SmaTimedReversionStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt
    slow_length: PositiveInt
    price_source: str
    below_slow_pct: PositiveFloat
    signal_exit_delay: PositiveInt
    profit_price_pct: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


PRICE_FIELDS = ("open", "high", "low", "close", "hl2", "hlc3", "ohlc4", "hlcc4")


def _price_source(bar: Bar, field: str) -> float:
    """从同一根已完成 K 线取标准价格源。"""
    if field in ("open", "high", "low", "close"):
        return float(getattr(bar, field))
    high, low = float(bar.high), float(bar.low)
    if field == "hl2":
        return (high + low) / 2
    close = float(bar.close)
    if field == "hlc3":
        return (high + low + close) / 3
    if field == "hlcc4":
        return (high + low + 2 * close) / 4
    return (float(bar.open) + high + low + close) / 4


class SmaTimedReversionSignal:
    def __init__(self, config: SmaTimedReversionStrategyConfig) -> None:
        self.fast = deque(maxlen=config.fast_length)
        self.slow = deque(maxlen=config.slow_length)
        self.multiplier = (100 - config.below_slow_pct) / 100
        self.delay = config.signal_exit_delay
        self.since_signal: int | None = None
        self.spread: float | None = None

    def update(self, price: float) -> tuple[bool, bool]:
        """返回（快线跌破折价慢线，距最近一次入场信号已达退出时限）。"""
        self.fast.append(price)
        self.slow.append(price)
        if len(self.fast) < self.fast.maxlen or len(self.slow) < self.slow.maxlen:
            return False, False
        current = sum(self.fast) / len(self.fast) - self.multiplier * sum(self.slow) / len(self.slow)
        buy = self.spread is not None and self.spread >= 0 > current
        self.spread = current
        if buy:
            self.since_signal = 0
        elif self.since_signal is not None:
            self.since_signal += 1
        return buy, self.since_signal is not None and self.since_signal >= self.delay


class SmaTimedReversionStrategy(Strategy):
    def __init__(self, config: SmaTimedReversionStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.price_source not in PRICE_FIELDS:
            raise ValueError("price_source must name a standard OHLC series")
        if not 0 < config.below_slow_pct < 100:
            raise ValueError("below_slow_pct must be between 0 and 100")
        super().__init__(config)
        self.instrument = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        if bar.bar_type != self.config.bar_type or bar.ts_event <= self._last_bar_ns:
            return
        price = float(bar.close)
        if not isfinite(price) or price <= 0:
            return
        self._last_bar_ns = bar.ts_event
        enter, exit_signal = self._signal.update(_price_source(bar, self.config.price_source))
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if positions and (
            exit_signal or any(
                price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100)
                or self._cash_target_met(position, price)
                for position in positions
            )
        ):
            self._exit_latched = True
            self._entry_blocked = enter

        if self._exit_latched:
            if working or inflight:
                # 先撤仍在工作的开仓单。撤单与成交竞态结束后再读取实际仓位。
                for order in working:
                    if not order.is_reduce_only and order.client_order_id not in self._cancel_requested:
                        self._cancel_requested.add(order.client_order_id)
                        self.cancel_order(order)
                return
            if positions:
                if not self._close_requested:
                    self._close_requested = True
                    for position in positions:
                        self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
            self._close_requested = False
            self._cancel_requested.clear()
            return
        if positions or working or inflight:
            return
        if enter and not self._entry_blocked:
            # 每个连续信号只提交一次。定量拒绝、订单拒绝或安全退出后需等待信号复位。
            self._entry_blocked = True
            self._submit_entry(price)

    def _cash_target_met(self, position, price: float) -> bool:
        # 源阈值是以均价缩放的结算币金额，而不是价格涨幅；实际盈亏包含合约乘数和持仓量。
        assert self.instrument is not None
        pnl = position.unrealized_pnl(self.instrument.make_price(price))
        target = float(position.avg_px_open) * self.config.profit_price_pct / 100
        return float(pnl) >= target

    def _submit_entry(self, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error,
            )
            return
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": float(quantity),
            },
        )
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = SmaTimedReversionSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False
