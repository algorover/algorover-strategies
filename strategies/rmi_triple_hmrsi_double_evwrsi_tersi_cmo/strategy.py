# 原始逻辑作者：burgercrisis。
# SPDX-License-Identifier: MPL-2.0
#
# 相对动量指数（RMI）组件沿用原作者的 MIT 授权。
# Copyright (c) 2018-present, Alex Orekhov (everget)
#
# MIT License
#
# Copyright (c) 2018 Alex Orekhov
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import isqrt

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

STRATEGY_SLUG = "rmi-triple-hmrsi-double-evwrsi-tersi-cmo"


class CompositeMomentumConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cmo_length: PositiveInt
    rmi_length: PositiveInt
    rmi_momentum: PositiveInt
    hull_rsi_length: PositiveInt
    hull_length: PositiveInt
    volume_rsi_length: PositiveInt
    volume_length: PositiveInt
    triple_rsi_length: PositiveInt
    triple_length: PositiveInt
    cmo_buy: float
    cmo_sell: float
    hull_buy: float
    hull_sell: float
    volume_buy: float
    volume_sell: float
    triple_buy: float
    triple_sell: float
    rmi_buy: float
    rmi_sell: float
    product_buy: float
    product_sell: float
    entry_base_quantity: PositiveFloat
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

class WilderAverage:
    """用长度 N 的简单均值作为 Wilder 递推种子。"""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed = []
        self.value = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
                self._seed.clear()
        else:
            self.value = (self.value * (self._period - 1) + value) / self._period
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


def advance_chain(stages, value: float | None) -> float | None:
    """缺值先等待。只有上一阶段产出后，下个级联才接受样本。"""
    for stage in stages:
        if value is None:
            break
        value = stage.update(value)
    return value


class CompositeOscillators:
    def __init__(self, config) -> None:
        self._previous_price = None
        self._previous_cmo = None
        self._cmo = deque(maxlen=config.cmo_length)
        self._rmi_prices = deque(maxlen=config.rmi_momentum + 1)
        self._rmi_up = WilderAverage(config.rmi_length)
        self._rmi_down = WilderAverage(config.rmi_length)
        self._hull_rsi = WilderRsi(config.hull_rsi_length)
        self._hulls = [HullAverage(config.hull_length) for _ in range(3)]
        self._vol_rsi = WilderRsi(config.volume_rsi_length)
        self._vol_window = deque(maxlen=config.volume_length)
        self._vol_emas = [Ema(config.volume_length) for _ in range(2)]
        self._triple_rsi = WilderRsi(config.triple_rsi_length)
        self._triple_emas = [Ema(config.triple_length) for _ in range(3)]
        self._buy = (config.cmo_buy, config.hull_buy, config.volume_buy, config.triple_buy, config.rmi_buy, config.product_buy)
        self._sell = (config.cmo_sell, config.hull_sell, config.volume_sell, config.triple_sell, config.rmi_sell, config.product_sell)

    def update(self, price: float, volume: float) -> int:
        if self._previous_price is not None:
            self._cmo.append(price - self._previous_price)
        self._previous_price = price
        abs_total = sum(abs(change) for change in self._cmo)
        cmo = 100 * sum(self._cmo) / abs_total if len(self._cmo) == self._cmo.maxlen and abs_total else None
        prior_cmo, self._previous_cmo = self._previous_cmo, cmo

        self._rmi_prices.append(price)
        rmi = None
        if len(self._rmi_prices) == self._rmi_prices.maxlen:
            change = price - self._rmi_prices[0]
            gain = self._rmi_up.update(max(change, 0.0))
            loss = self._rmi_down.update(max(-change, 0.0))
            if gain is not None and loss is not None:
                rmi = 50.0 if loss == 0 else 50.0 - 100.0 / (1.0 + gain / loss)

        hull = advance_chain(self._hulls, self._hull_rsi.update(price))
        volume_rsi = self._vol_rsi.update(price)
        if volume_rsi is not None:
            self._vol_window.append((volume_rsi * volume, volume))
        vol_sum = sum(weight for _, weight in self._vol_window)
        volume_ema = None
        if len(self._vol_window) == self._vol_window.maxlen and vol_sum > 0:
            volume_ema = advance_chain(self._vol_emas, sum(value for value, _ in self._vol_window) / vol_sum)
        triple = advance_chain(self._triple_emas, self._triple_rsi.update(price))
        if any(value is None for value in (prior_cmo, cmo, hull, volume_ema, triple, rmi)):
            return 0

        # 乘积分支使用未减 50、未乘 10 的原始 HMA RSI。
        others = ((hull - 50) * 10, (volume_ema - 50) * 5, (triple - 50) * 10, rmi, hull * rmi / 25)
        long = prior_cmo <= self._buy[0] < cmo and all(a < b for a, b in zip(others, self._buy[1:]))
        short = prior_cmo >= self._sell[0] > cmo and all(a > b for a, b in zip(others, self._sell[1:]))
        return int(long) - int(short)


class CompositeMomentum(Strategy):
    def __init__(self, config: CompositeMomentumConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not all(isfinite(value) for value in (config.cmo_buy, config.cmo_sell, config.hull_buy, config.hull_sell, config.volume_buy, config.volume_sell, config.triple_buy, config.triple_sell, config.rmi_buy, config.rmi_sell, config.product_buy, config.product_sell)):
            raise ValueError("oscillator thresholds must be finite")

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
        volume = float(bar.volume)
        if not isfinite(volume) or volume < 0:
            return
        self._last_bar_ns = bar.ts_event
        direction = self._signal.update(price, volume)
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
        self._signal = CompositeOscillators(self.config)
        self._last_bar_ns = -1
        self._last_price = 0.0
        self._pending: tuple[int, int] | None = None
        self._close_latched = self._close_requested = False
        self._cancel_requested = set()
