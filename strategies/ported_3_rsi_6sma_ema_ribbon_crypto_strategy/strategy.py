# 原始逻辑作者：exlux99。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, PositionSide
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

STRATEGY_SLUG = "ported-3-rsi-6sma-ema-ribbon-crypto-strategy"


class ThreeRsiRibbonConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_source: str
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



class RsiRibbon:
    """以一组固定窗口均线保存本根均值与和上根的变化。"""

    def __init__(self, rsi_length: int, periods: tuple[int, ...]) -> None:
        self._rsi = WilderRsi(rsi_length)
        self._windows = {period: deque(maxlen=period) for period in periods}
        self._prior: dict[int, float] = {}

    def update(self, price: float) -> tuple[dict[int, float], dict[int, float]]:
        rsi = self._rsi.update(price)
        current, changes = {}, {}
        if rsi is None:
            return current, changes
        for period, window in self._windows.items():
            window.append(rsi)
            if len(window) != period:
                continue
            value = sum(window) / period
            current[period] = value
            if period in self._prior:
                changes[period] = value - self._prior[period]
        self._prior = current
        return current, changes


class CrossRibbonState:
    """按源码实际的跨 RSI 组比较生成方向，信号标志不依赖成交。"""

    COMPARED = (30, 50, 70, 90)

    def __init__(self, cfg) -> None:
        periods = (5, *self.COMPARED, 100)
        self._fast = RsiRibbon(50, (5, 100))
        self._mid = RsiRibbon(75, periods)
        self._slow = RsiRibbon(100, periods)
        self._opened = False
        self._source = cfg.signal_source

    @staticmethod
    def _color(change: float | None, primary: float | None, reference: float | None) -> str:
        # 源条件中零斜率且低于基准先匹配下降色。
        if change is None or primary is None or reference is None:
            return "neutral"
        if primary > reference and change >= 0:
            return "up_above"
        if primary < reference:
            return "down_below" if change <= 0 else "up_below"
        return "neutral"

    @classmethod
    def _group(
        cls,
        current: dict[int, float],
        changes: dict[int, float],
        fast_five: float | None,
        below_ninety_reference: float | None,
    ) -> tuple[bool, bool]:
        own_reference = current.get(100)
        lead = cls._color(changes.get(5), current.get(5), own_reference)
        ribbon = [cls._color(changes.get(period), fast_five, own_reference) for period in cls.COMPARED]
        last_below = cls._color(changes.get(90), fast_five, below_ninety_reference)
        long = (
            lead == "up_above" and all(color == lead for color in ribbon)
            or lead == "up_below" and all(color == lead for color in ribbon[:-1]) and last_below == lead
        )
        short = lead == "down_below" and all(color == lead for color in ribbon)
        return long, short

    def update(self, opening: float, high: float, low: float, close: float) -> int:
        values = {
            "open": opening, "high": high, "low": low, "close": close,
            "hl2": (high + low) / 2, "hlc3": (high + low + close) / 3,
            "ohlc4": (opening + high + low + close) / 4, "hlcc4": (high + low + 2 * close) / 4,
        }
        sample = values[self._source]
        fast, _ = self._fast.update(sample)
        mid, mid_change = self._mid.update(sample)
        slow, slow_change = self._slow.update(sample)
        # 两组辅助均线都以 RSI50 的 SMA5 为比较左值。RSI75 的绿色末项另用 RSI50 的 SMA100。
        mid_long, mid_short = self._group(mid, mid_change, fast.get(5), fast.get(100))
        slow_long, slow_short = self._group(slow, slow_change, fast.get(5), slow.get(100))
        if not self._opened and (mid_long or slow_long):
            self._opened = True
            return 1
        if self._opened and (mid_short or slow_short):
            self._opened = False
            return -1
        return 0


class ThreeRsiRibbon(Strategy):
    def __init__(self, config: ThreeRsiRibbonConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.signal_source not in ("open", "high", "low", "close", "hl2", "hlc3", "ohlc4", "hlcc4"):
            raise ValueError("unsupported price source")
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
        opening, high, low = float(bar.open), float(bar.high), float(bar.low)
        if not all(isfinite(value) and value > 0 for value in (opening, high, low)):
            return
        self._last_bar_ns = bar.ts_event
        direction = self._signal.update(opening, high, low, price)
        if not allow_orders or self.instrument is None:
            return
        self._last_price = price
        positions, working, inflight = self._state()
        position = positions[0] if positions else None
        if self._pending is not None and bar.ts_event - self._pending[1] > self.config.bar_type.spec.timedelta.value:
            self._pending = None
        if position is not None and self._stop_hit(position, price):
            self._close_latched = True
            self._pending = None
        elif direction and not self._close_latched and (position is None or self._direction(position) != direction):
            self._pending = direction, bar.ts_event
            if position is not None:
                self._close_latched = True
        self._reconcile()

    def _state(self):
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return (
            self.cache.positions_open(**filters),
            self.cache.orders_open(**filters),
            self.cache.orders_inflight(**filters),
        )

    @staticmethod
    def _direction(position) -> int:
        return 1 if position.side == PositionSide.LONG else -1

    def _cancel(self, order) -> None:
        if order.client_order_id not in self._cancel_requested:
            self._cancel_requested.add(order.client_order_id)
            self.cancel_order(order)

    def _reconcile(self) -> None:
        """终结旧单后才换保护或反手。回调每次读取实仓，包含竞态中的额外成交。"""
        positions, working, inflight = self._state()
        position = positions[0] if positions else None
        if position is not None and self._pending is not None:
            pending_direction, _ = self._pending
            if pending_direction != self._direction(position):
                self._close_latched = True
        if self._close_latched:
            for order in working:
                if not order.is_reduce_only:
                    self._cancel(order)
            if working or inflight:
                return
            if position is not None:
                if not self._close_requested:
                    self._close_requested = True
                    self.close_position(position, reduce_only=True)
                return
            self._close_latched = self._close_requested = False

        if position is None:
            if not working and not inflight and self._pending is not None:
                direction, _ = self._pending
                self._pending = None
                side = OrderSide.BUY if direction > 0 else OrderSide.SELL
                self._submit_entry(self._last_price, side)
            return

    def on_position_opened(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self._last_price > 0:
            self._reconcile()

    def on_position_changed(self, event) -> None:
        self.on_position_opened(event)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._close_latched = True
        self._reconcile()

    def on_order_accepted(self, event) -> None:
        # 风控意图产生时还在路上的入场单，需要在确认后立即撤余量。
        if event.instrument_id == self.config.instrument_id and self._close_latched:
            self._reconcile()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only:
                self._close_requested = False
            self._reconcile()

    def on_order_expired(self, event) -> None:
        self.on_order_canceled(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only:
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

    def _submit_entry(self, price: float, side: OrderSide) -> None:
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
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = CrossRibbonState(self.config)
        self._last_bar_ns = -1
        self._last_price = 0.0
        self._pending: tuple[int, int] | None = None
        self._close_latched = self._close_requested = False
        self._cancel_requested = set()
