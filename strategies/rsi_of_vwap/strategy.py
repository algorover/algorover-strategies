# 原始逻辑作者：mohanee。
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

STRATEGY_SLUG = "rsi-of-vwap"


class VwapRsiScaleOutStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt
    ema_length: PositiveInt
    buy_rsi: float
    exit_rsi: float
    risk_budget_pct: float
    source_stop_pct: float
    partial_enabled: bool
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class WilderRsi:
    def __init__(self, rsi_length: int) -> None:
        self.rsi_length = rsi_length
        self._previous_close = None
        self._seed_count = 0
        self._gain = 0.0
        self._loss = 0.0
        self.rsi: float | None = None

    def update(self, close: float) -> float | None:
        """返回 Wilder RSI，首批涨跌平均尚未齐备时返回 None。"""
        previous = self._previous_close
        self._previous_close = close
        if previous is None:
            return None

        gain, loss = max(close - previous, 0.0), max(previous - close, 0.0)
        length = self.rsi_length
        if self._seed_count < length:
            self._seed_count += 1
            self._gain += gain
            self._loss += loss
            if self._seed_count < length:
                return None
            self._gain /= length
            self._loss /= length
        else:
            self._gain = (self._gain * (length - 1) + gain) / length
            self._loss = (self._loss * (length - 1) + loss) / length
        if self._loss == 0:
            self.rsi = 100.0
        else:
            self.rsi = 100.0 - 100.0 / (1.0 + self._gain / self._loss)
        return self.rsi


class SessionVwapRsiSignal:
    DAY_NS = 86_400_000_000_000

    def __init__(self, settings: VwapRsiScaleOutStrategyConfig) -> None:
        self.settings = settings
        self.rsi = WilderRsi(settings.rsi_length)
        self.ema: float | None = None
        self.previous_rsi: float | None = None
        self.session: int | None = None
        self.value = self.volume = 0.0
        self.vwap: float | None = None

    def update(self, ts_open: int, high: float, low: float, close: float, volume: float) -> tuple[bool, bool, bool]:
        """返回（入场，全平，减三分之一）；UTC 会话清空 VWAP，保留跨会话 RSI。"""
        session = ts_open // self.DAY_NS
        if session != self.session:
            self.session = session
            self.value = self.volume = 0.0
        self.value += (high + low + close) / 3 * volume
        self.volume += volume
        alpha = 2 / (self.settings.ema_length + 1)
        self.ema = close if self.ema is None else self.ema + alpha * (close - self.ema)
        self.vwap = self.value / self.volume if self.volume > 0 else None
        previous = self.previous_rsi
        current = self.rsi.update(self.vwap) if self.vwap is not None else None
        self.previous_rsi = current
        if previous is None or current is None:
            return False, False, False
        enter = previous <= self.settings.buy_rsi < current and close > self.ema
        flatten = previous >= self.settings.exit_rsi > current
        partial = self.settings.partial_enabled and previous <= 99 < current
        return enter, flatten, partial


class VwapRsiScaleOutStrategy(Strategy):
    def __init__(self, config: VwapRsiScaleOutStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.rsi_length > 50 or not 30 <= config.buy_rsi <= 100 or not 0 <= config.exit_rsi <= 100:
            raise ValueError("RSI parameters are outside their configured ranges")
        if any(not isfinite(value) or value < 1 for value in (config.risk_budget_pct, config.source_stop_pct)):
            raise ValueError("Risk budget and source stop must be at least 1%")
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
        # 兼容整点收盘和场所将收盘标在整点前的最后一毫秒。
        duration_ns = self.config.bar_type.spec.timedelta.value
        opening_ns = (bar.ts_event - 1) // duration_ns * duration_ns
        enter, exit_signal, partial = self._signal.update(
            opening_ns, float(bar.high), float(bar.low), price, float(bar.volume),
        )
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
                self._price_exit(position, price)
                for position in positions
            )
        ):
            self._exit_latched = True
            self._entry_blocked = enter

        if self._exit_latched:
            if working or inflight:
                # 先撤仍在工作的开仓单。撤单与成交竞态结束后再读取实际仓位。
                for order in working:
                    cancelable = not order.is_reduce_only or "partial-exit" in (order.tags or ())
                    if cancelable and order.client_order_id not in self._cancel_requested:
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
        if working or inflight:
            return
        if positions:
            if partial:
                self._reduce_third(positions[0], price)
            return
        if enter and not self._entry_blocked:
            # 每个连续信号只提交一次。定量拒绝、订单拒绝或安全退出后需等待信号复位。
            self._entry_blocked = True
            self._submit_entry(price)

    def _price_exit(self, position, price: float) -> bool:
        average = float(position.avg_px_open)
        if price <= average * (1 - self.config.stop_loss_pct / 100):
            return True
        assert self.instrument is not None
        base_quantity = float(position.quantity) * float(self.instrument.multiplier)
        return base_quantity >= 1 and price < average * (1 - self.config.source_stop_pct / 100)

    def _reduce_third(self, position, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            quantity = round_order_quantity(
                raw_quantity=float(position.quantity) / 3,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            # 只减仓单不受 Binance 开仓最低名义额约束，仍须满足数量步长。
            validate_order_minimums(
                quantity=float(quantity), price=price, contract_multiplier=float(instrument.multiplier),
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error,
            )
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.SELL,
            quantity=quantity, reduce_only=True, tags=["partial-exit"],
        )
        self.submit_order(order, position_id=position.id)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self._exit_latched:
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only and "partial-exit" not in (order.tags or ()):
                self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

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
                # 未满额时保留原风险比例，接近满额时留 1% 价格和费用缓冲。
                strategy_size_multiplier=min(self.config.risk_budget_pct / self.config.source_stop_pct, 0.99),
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
        self._signal = SessionVwapRsiSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False
