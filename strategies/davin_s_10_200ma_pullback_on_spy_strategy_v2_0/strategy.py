# 原始逻辑作者：Gold_D_Roger。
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

STRATEGY_SLUG = "davin-s-10-200ma-pullback-on-spy-strategy-v2-0"


class SpyDavinPullbackConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_length: PositiveInt
    fast_length: PositiveInt
    stop_mean_length: PositiveInt
    source_loss_fraction: float
    lower_close_only: bool
    allow_drawdown_entry: bool
    drawdown_pct: float
    stop_on_ma: bool
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class SpyPullbackSignal:
    """长均线以上短线回调，或从 52 根高点下跌，触发多侧。"""

    def __init__(self, cfg: SpyDavinPullbackConfig) -> None:
        self.cfg = cfg
        self._slow: deque[float] = deque(maxlen=cfg.slow_length)
        self._fast: deque[float] = deque(maxlen=cfg.fast_length)
        self._stop_mean: deque[float] = deque(maxlen=cfg.stop_mean_length)
        self._highs: deque[float] = deque(maxlen=52)
        self._previous_low: float | None = None

    @staticmethod
    def _average(values: deque[float], price: float) -> float | None:
        values.append(price)
        return sum(values) / len(values) if len(values) == values.maxlen else None

    def update(self, close: float, high: float, low: float) -> tuple[bool, bool]:
        previous_low, self._previous_low = self._previous_low, low
        slow = self._average(self._slow, close)
        fast = self._average(self._fast, close)
        stop_mean = self._average(self._stop_mean, close)
        self._highs.append(high)
        top = max(self._highs)
        pullback = slow is not None and fast is not None and slow < close < fast
        drawdown = self.cfg.allow_drawdown_entry and 100 * (top - close) / top > self.cfg.drawdown_pct
        regain = fast is not None and close > fast and (
            not self.cfg.lower_close_only or (previous_low is not None and close < previous_low)
        )
        ma_stop = self.cfg.stop_on_ma and slow is not None and stop_mean is not None and stop_mean < slow
        return pullback or drawdown, regain or ma_stop


class SpyDavinPullback(Strategy):
    def __init__(self, config: SpyDavinPullbackConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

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
        enter, exit_signal = self._signal.update(price, float(bar.high), float(bar.low))
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        # 原源码在开仓信号的下一根用开盘价设置源止损锚点，独立风控仍使用成交均价。
        if self._await_source_open:
            self._source_open = float(bar.open)
            self._await_source_open = False
        source_stop = (
            self._source_open is not None
            and (self._source_open - price) / price > self.config.source_loss_fraction
        )
        if positions and (
            exit_signal or source_stop or any(
                price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100)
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
            self._await_source_open = True
            self._submit_entry(price)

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
                rounder=lambda raw: instrument.make_qty(
                    int(raw) if self.config.instrument_id.venue.value == "ALPACA" else raw,
                    round_down=True,
                ),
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
        self._signal = SpyPullbackSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False
        self._await_source_open = False
        self._source_open: float | None = None

    def on_save(self) -> dict[str, bytes]:
        """保存已捕获的下一根开盘价和是否等待该开盘。"""
        state = {"await_source_open": b"1" if self._await_source_open else b"0"}
        if self._source_open is not None:
            state["source_open"] = repr(self._source_open).encode("ascii")
        return state

    def on_load(self, state: dict[str, bytes]) -> None:
        self._await_source_open = state.get("await_source_open") == b"1"
        if "source_open" in state:
            opening = float(state["source_open"])
            if not isfinite(opening) or opening <= 0:
                raise ValueError("Invalid stored opening price")
            self._source_open = opening
