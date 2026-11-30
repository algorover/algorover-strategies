# 原始逻辑作者：Wunderbit Trading。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from decimal import Decimal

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

STRATEGY_SLUG = "automated-bitcoin-btc-investment-strategy-from"


class BtcTwoTargetTrendConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lead_type: str
    follow_type: str
    lead_length: PositiveInt
    follow_length: PositiveInt
    atr_length: PositiveInt
    atr_multiple: float
    first_target_pct: float
    second_target_pct: float
    first_slice_pct: float
    second_slice_pct: float
    source_stop_pct: float
    enable_long: bool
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

class TrendAverage:
    """实现收盘 EMA、SMA、TEMA 和回归线窗口末端 LSMA。"""

    def __init__(self, length: int, mode: str) -> None:
        self._mode = mode
        self._length = length
        self._values = deque(maxlen=length)
        self._emas = [Ema(length) for _ in range(3)]
        center = (length - 1) / 2
        self._regression_weights = tuple(i - center for i in range(length))
        self._regression_divisor = sum(weight * weight for weight in self._regression_weights)

    def update(self, value: float) -> float | None:
        if self._mode == "ema":
            return self._emas[0].update(value)
        if self._mode == "tema":
            a, b, c = self._emas
            first = a.update(value)
            second = b.update(first)
            return 3 * first - 3 * second + c.update(second)
        self._values.append(value)
        if len(self._values) < self._length:
            return None
        average = sum(self._values) / self._length
        if self._mode == "sma" or self._regression_divisor == 0:
            return average
        slope = sum(weight * sample for weight, sample in zip(self._regression_weights, self._values)) / self._regression_divisor
        return average + self._regression_weights[-1] * slope


class TrendAndTrail:
    """返回入场及市价退出条件。保护轨以自定义 ATR 首个 TR 初始化。"""

    def __init__(self, cfg) -> None:
        self._lead = TrendAverage(cfg.lead_length, cfg.lead_type)
        self._follow = TrendAverage(cfg.follow_length, cfg.follow_type)
        self._prior_difference = None
        self._atr = None
        self._trail = 0.0
        self._trail_history = deque(maxlen=50)
        self._previous_close = None
        self._cfg = cfg

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        previous, self._previous_close = self._previous_close, close
        if previous is not None:
            tr = max(high - low, abs(high - previous), abs(low - previous))
            self._atr = tr if self._atr is None else self._atr + (tr - self._atr) / self._cfg.atr_length
            distance = self._cfg.atr_multiple * self._atr
            if close < self._trail and previous < self._trail:
                self._trail = min(self._trail, close + distance)
            else:
                self._trail = close - distance if close > self._trail else close + distance
            self._trail_history.append(self._trail)
        lead, follow = self._lead.update(close), self._follow.update(close)
        difference = lead - follow if lead is not None and follow is not None else None
        prior, self._prior_difference = self._prior_difference, difference
        ceiling = max(self._trail_history) if len(self._trail_history) == self._trail_history.maxlen else None
        bullish = prior is not None and difference is not None and prior <= 0 < difference
        bearish = prior is not None and difference is not None and prior >= 0 > difference
        return bullish and ceiling is not None and close > ceiling, bearish or ceiling is not None and close < ceiling


class BtcTwoTargetTrend(Strategy):
    def __init__(self, config: BtcTwoTargetTrendConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        allowed = ("lsma", "tema", "ema", "sma")
        if config.lead_type not in allowed or config.follow_type not in allowed:
            raise ValueError("unsupported trend average")
        if not isfinite(config.atr_multiple) or config.atr_multiple < 1:
            raise ValueError("invalid ATR multiplier")
        if not 0 < config.source_stop_pct < 100:
            raise ValueError("invalid source stop distance")
        if not all(isfinite(value) and value > 0 for value in (config.first_target_pct, config.second_target_pct)):
            raise ValueError("target percentages must be positive and finite")
        if not 0 <= config.first_slice_pct <= 100 or not 0 <= config.second_slice_pct <= 100:
            raise ValueError("target slices must be between zero and 100")
        if config.first_slice_pct + config.second_slice_pct > 100:
            raise ValueError("target slices cannot exceed 100 percent")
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
        high, low, close = map(float, (bar.high, bar.low, bar.close))
        if not all(isfinite(price) and price > 0 for price in (high, low, close)):
            return
        self._last_bar_ns = bar.ts_event
        enter, exit_signal = self._signal.update(high, low, close)
        if not allow_orders or self.instrument is None:
            return
        positions, working, inflight = self._state()
        if positions:
            position = positions[0]
            average = float(position.avg_px_open)
            source_stop = close < average * (1 - self.config.source_stop_pct / 100)
            runtime_stop = close <= average * (1 - self.config.stop_loss_pct / 100)
            self._exit_latched |= runtime_stop or self.config.enable_long and (exit_signal or source_stop)
        if self._exit_latched:
            self._reconcile_exit(positions, working, inflight)
        elif positions and self.config.enable_long:
            # 源策略只在收盘根能读到真实均价。首次成交回调不会提前挂目标。
            self._reconcile_targets(positions[0], working, inflight)
        elif enter and self.config.enable_long and not working and not inflight:
            self._submit_entry(close)

    @staticmethod
    def _is_target(order) -> bool:
        return any(tag.startswith("source-tp:") for tag in (order.tags or ()))

    def _reconcile_targets(self, position, working, inflight) -> None:
        """每腿以上游初次入场成交量保留，历史成交永久冲减该腿份额。"""
        if any(order.is_reduce_only for order in inflight):
            return
        opening = self.cache.order(position.opening_order_id)
        if opening is None:
            return
        entry_id = str(position.opening_order_id)
        tags = (f"source-tp:1:{entry_id}", f"source-tp:2:{entry_id}")
        filled = {tag: Decimal(0) for tag in tags}
        for order in self.cache.orders_for_position(position.id):
            for tag in order.tags or ():
                if tag in filled:
                    filled[tag] += Decimal(str(order.filled_qty))
        initial = Decimal(str(opening.filled_qty))
        unreserved = Decimal(str(position.quantity))
        target_price_pcts = (self.config.first_target_pct, self.config.second_target_pct)
        slices = (self.config.first_slice_pct, self.config.second_slice_pct)
        for tag, pct, share in zip(tags, target_price_pcts, slices):
            order = next((order for order in working if tag in (order.tags or ())), None)
            desired = min(unreserved, max(initial * Decimal(str(share)) / 100 - filled[tag], Decimal(0)))
            if not desired:
                if order is not None and order.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(order.client_order_id)
                    self.cancel_order(order)
                continue
            try:
                quantity = self.instrument.make_qty(desired, round_down=True)
            except ValueError:
                if order is not None and order.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(order.client_order_id)
                    self.cancel_order(order)
                continue
            unreserved -= Decimal(str(quantity))
            price = self.instrument.make_price(float(position.avg_px_open) * (1 + pct / 100))
            if order is not None:
                if order.client_order_id not in self._cancel_requested and (price != order.price or quantity != order.leaves_qty):
                    total = self.instrument.make_qty(
                        Decimal(str(order.filled_qty)) + Decimal(str(quantity)), round_down=True,
                    )
                    self.modify_order(order, price=price, quantity=total)
            else:
                self.submit_order(self.order_factory.limit(
                    instrument_id=self.config.instrument_id, order_side=OrderSide.SELL, quantity=quantity,
                    price=price, reduce_only=True, tags=[tag],
                ), position_id=position.id)

    def _state(self):
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return self.cache.positions_open(**filters), self.cache.orders_open(**filters), self.cache.orders_inflight(**filters)

    def _reconcile_exit(self, positions, working, inflight) -> None:
        """先撤所有本策略挂单；撤单途中成交的数量也纳入真实平仓。"""
        for order in working:
            if order.client_order_id not in self._cancel_requested and (not order.is_reduce_only or self._is_target(order)):
                self._cancel_requested.add(order.client_order_id)
                self.cancel_order(order)
        if working or inflight:
            return
        if positions:
            if not self._close_requested:
                self._close_requested = True
                for position in positions:
                    self.close_position(position, reduce_only=True)
            return
        self._exit_latched = self._close_requested = False
        self._cancel_requested.clear()

    def on_order_accepted(self, event) -> None:
        # 退出信号可能早于入场订单确认，确认后立即撤余量。
        if event.instrument_id == self.config.instrument_id and self._exit_latched:
            self._reconcile_exit(*self._state())

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only and not self._is_target(order):
                self._close_requested = False
                return
            if self._exit_latched:
                self._reconcile_exit(*self._state())

    def on_order_expired(self, event) -> None:
        self.on_order_canceled(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only and not self._is_target(order):
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_position_changed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self._exit_latched:
            self._reconcile_exit(*self._state())

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._exit_latched = True
            self._reconcile_exit(*self._state())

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
        self._signal = TrendAndTrail(self.config)
        self._last_bar_ns = -1
        self._exit_latched = self._close_requested = False
        self._cancel_requested = set()
