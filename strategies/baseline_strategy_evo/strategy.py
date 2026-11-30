# 原始逻辑作者：EvoCrypto。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import exp, isqrt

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

STRATEGY_SLUG = "baseline-strategy-evo"


class BaselineHighLowConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt
    average_type: str
    close_source: str
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2 / (length + 1)
        self.value: float | None = None

    def update(self, sample: float) -> float:
        """以第一个有效输入初始化，随后递推指数平均。"""
        if self.value is None:
            self.value = sample
        else:
            self.value += self.alpha * (sample - self.value)
        return self.value
class WeightedAverage:
    def __init__(self, length: int) -> None:
        self._samples = deque(maxlen=length)
        self._weight = length * (length + 1) / 2

    def update(self, value: float) -> float | None:
        self._samples.append(value)
        if len(self._samples) < self._samples.maxlen:
            return None
        return sum(i * sample for i, sample in enumerate(self._samples, 1)) / self._weight


class HullAverage:
    def __init__(self, length: int) -> None:
        self._half = WeightedAverage(max(1, length // 2))
        self._full = WeightedAverage(length)
        self._root = WeightedAverage(isqrt(length))

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        return self._root.update(2 * half - full) if full is not None and half is not None else None



class BaselineAverage:
    """计算单根周期下的通道均线。各方向拥有独立的递推和窗口。"""

    def __init__(self, period: int, mode: str) -> None:
        self._period = period
        self._mode = mode
        self._history = deque(maxlen=period)
        self._ema = Ema(period)
        self._hull = HullAverage(period)
        self._rma = None
        sigma = period / 6
        center = 0.85 * (period - 1)
        self._alma_weights = [exp(-((i - center) ** 2) / (2 * sigma * sigma)) for i in range(period)]

    def update(self, price: float, volume: float) -> float | None:
        mode = self._mode
        if mode == "ema":
            return self._ema.update(price)
        if mode == "hma":
            return self._hull.update(price)
        self._history.append((price, volume))
        if len(self._history) < self._period:
            return None
        values = [price for price, _ in self._history]
        if mode == "vwma":
            total = sum(volume for _, volume in self._history)
            return sum(price * volume for price, volume in self._history) / total if total > 0 else None
        if mode == "wma":
            return sum(i * price for i, price in enumerate(values, 1)) / (self._period * (self._period + 1) / 2)
        if mode == "alma":
            return sum(weight * price for weight, price in zip(self._alma_weights, values)) / sum(self._alma_weights)
        if mode == "donchian":
            return (max(values) + min(values)) / 2
        if mode == "rma":
            self._rma = sum(values) / self._period if self._rma is None else self._rma + (price - self._rma) / self._period
            return self._rma
        return sum(values) / self._period


class BaselineDirection:
    """上破高价均线或下破低价均线时改变持久状态，带内继续原方向。"""

    def __init__(self, cfg) -> None:
        self._upper = BaselineAverage(cfg.length, cfg.average_type)
        self._lower = BaselineAverage(cfg.length, cfg.average_type)
        self._source = cfg.close_source
        self._direction = 0

    def update(self, opening: float, high: float, low: float, close: float, volume: float) -> int:
        upper = self._upper.update(high, volume)
        lower = self._lower.update(low, volume)
        if upper is None or lower is None:
            return self._direction
        price = {
            "close": close, "ohlc4": (opening + high + low + close) / 4,
            "hlc3": (high + low + close) / 3, "hl2": (high + low) / 2,
        }[self._source]
        if price > upper:
            self._direction = 1
        elif price < lower:
            self._direction = -1
        return self._direction


class BaselineHighLow(Strategy):
    def __init__(self, config: BaselineHighLowConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.average_type not in ("sma", "ema", "hma", "rma", "wma", "vwma", "alma", "donchian"):
            raise ValueError("unsupported average type")
        if config.close_source not in ("close", "ohlc4", "hlc3", "hl2"):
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
        volume = float(bar.volume)
        if not isfinite(volume) or volume < 0:
            return
        self._last_bar_ns = bar.ts_event
        direction = self._signal.update(opening, high, low, price, volume)
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0
        self._last_price = price
        positions, working, inflight = self._state()
        position = positions[0] if positions else None
        if self._pending is not None and bar.ts_event - self._pending[1] > self.config.bar_type.spec.timedelta.value:
            self._pending = None
        if position is not None and self._stop_hit(position, price):
            self._close_latched = True
            self._blocked_direction = direction
            self._pending = None
        elif direction and direction != self._blocked_direction and not self._close_latched and (position is None or self._direction(position) != direction):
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
                self._blocked_direction = direction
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
            # 原始定量为固定基础资产单位。将其折成共享函数的名义额倍率，
            # 超过当前权益上限时由共享定量拒绝，保留原单位而不静默截断。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = (
                float(self.config.entry_base_quantity) * price / budget if budget > 0 else 1.0
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=size_multiplier,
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
        self._signal = BaselineDirection(self.config)
        self._last_bar_ns = -1
        self._last_price = 0.0
        self._blocked_direction = 0
        self._pending: tuple[int, int] | None = None
        self._close_latched = self._close_requested = False
        self._cancel_requested = set()
