# 原始逻辑作者：HamidBox。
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

STRATEGY_SLUG = "macd-5-in-1"


class FiveModeMacdLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    mode: str
    fast_length: PositiveInt
    slow_length: PositiveInt
    signal_length: PositiveInt
    oscillator_sma: bool
    signal_sma: bool
    macd_cap: float
    filter_length: PositiveInt
    filter_type: str
    rsi_length: PositiveInt
    rsi_low: float
    rsi_high: float
    entry_cash: float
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



class Average:
    """计算原模式中实际用到的均线，缺少样本时不产生值。"""

    def __init__(self, length: int, mode: str) -> None:
        self._length = length
        self._mode = mode
        self._window = deque(maxlen=length)
        self._emas = [Ema(length) for _ in range(3)] if mode in ("dema", "tema") else [Ema(length)]
        self._rma = None

    def update(self, price: float, volume: float = 0.0) -> float | None:
        mode = self._mode
        if mode in ("ema", "dema", "tema"):
            first = self._emas[0].update(price)
            if mode == "ema":
                return first
            second = self._emas[1].update(first)
            if mode == "dema":
                return 2 * first - second
            return 3 * (first - second) + self._emas[2].update(second)
        self._window.append((price, volume))
        if len(self._window) < self._length:
            return None
        if mode == "vwma":
            total_volume = sum(weight for _, weight in self._window)
            return sum(price * weight for price, weight in self._window) / total_volume if total_volume else None
        if mode == "wma":
            return sum(i * price for i, (price, _) in enumerate(self._window, 1)) / (self._length * (self._length + 1) / 2)
        if mode == "rma" and self._rma is not None:
            self._rma += (price - self._rma) / self._length
            return self._rma
        average = sum(price for price, _ in self._window) / self._length
        if mode == "rma":
            self._rma = average
        return average


class FiveMacdModes:
    """每次只选择一个交易 ID 的规则，返回开多和关闭该 ID 的两个标志。"""

    def __init__(self, cfg) -> None:
        osc_type = "sma" if cfg.oscillator_sma else "ema"
        self._fast = Average(cfg.fast_length, osc_type)
        self._slow = Average(cfg.slow_length, osc_type)
        self._signal = Average(cfg.signal_length, "sma" if cfg.signal_sma else "ema")
        self._filter_hi = Average(cfg.filter_length, cfg.filter_type)
        self._filter_low = Average(cfg.filter_length, cfg.filter_type)
        self._rsi = WilderRsi(cfg.rsi_length)
        self._prior_difference = None
        self._compares = deque(maxlen=4)
        self._cfg = cfg

    def update(self, high: float, low: float, close: float, volume: float) -> tuple[bool, bool]:
        cfg = self._cfg
        fast, slow = self._fast.update(close), self._slow.update(close)
        rsi = self._rsi.update(close)
        mode = cfg.mode
        # 普通价格带分支入场比较低价均线，退出比较高价均线。DEMA/TEMA 两端都使用收盘。
        zone = mode == "ma_zone" and cfg.filter_type not in ("dema", "tema")
        upper = self._filter_hi.update(high if zone else close, volume)
        lower = self._filter_low.update(low if zone else close, volume)
        self._compares.appendleft((close, lower, upper))
        if fast is None or slow is None:
            return False, False
        macd = fast - slow
        sig = self._signal.update(macd)
        if sig is None:
            return False, False
        difference = macd - sig
        prior, self._prior_difference = self._prior_difference, difference
        if prior is None or mode == "disabled":
            return False, False
        enter = prior < 0 < difference
        exit_signal = prior > 0 > difference
        if mode == "overbought":
            enter &= max(macd, sig) < cfg.macd_cap
        elif mode == "rsi_range":
            enter &= rsi is not None and cfg.rsi_low < rsi < cfg.rsi_high
        elif mode in ("close_ma", "ma_zone"):
            enter &= any(limit is not None and price > limit for price, limit, _ in self._compares)
            # 源 close_ma 普通均线的当前根退出条件为大于，前三根则小于。
            ordinary_close = mode == "close_ma" and cfg.filter_type not in ("dema", "tema")
            exit_signal &= any(
                limit is not None and (price > limit if ordinary_close and index == 0 else price < limit)
                for index, (price, _, limit) in enumerate(self._compares)
            )
        return enter, exit_signal


class FiveModeMacdLong(Strategy):
    def __init__(self, config: FiveModeMacdLongConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.mode not in ("disabled", "cross", "overbought", "close_ma", "ma_zone", "rsi_range"):
            raise ValueError("unsupported MACD mode")
        if config.filter_type not in ("ema", "sma", "rma", "wma", "vwma", "dema", "tema"):
            raise ValueError("unsupported filter average")
        if not 0 <= config.rsi_low < config.rsi_high <= 100:
            raise ValueError("invalid RSI range")
        if not isfinite(config.entry_cash) or config.entry_cash <= 0 or not isfinite(config.macd_cap):
            raise ValueError("cash and MACD cap must be finite, with positive cash")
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
        high, low, close, volume = map(float, (bar.high, bar.low, bar.close, bar.volume))
        if not all(isfinite(price) and price > 0 for price in (high, low, close)) or not isfinite(volume) or volume < 0:
            return
        self._last_bar_ns = bar.ts_event
        entry, exit_signal = self._signal.update(high, low, close, volume)
        if not allow_orders or self.instrument is None:
            return
        positions, working, inflight = self._state()
        if positions:
            average = float(positions[0].avg_px_open)
            self._exit_latched |= exit_signal or close <= average * (1 - self.config.stop_loss_pct / 100)
        if self._exit_latched:
            self._reconcile_exit(positions, working, inflight)
        elif entry and not positions and not working and not inflight:
            self._submit_entry(close)

    def _state(self):
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return self.cache.positions_open(**filters), self.cache.orders_open(**filters), self.cache.orders_inflight(**filters)

    def _reconcile_exit(self, positions, working, inflight) -> None:
        """先撤剩余入场单；撤单途中成交的数量也纳入真实平仓。"""
        for order in working:
            if not order.is_reduce_only and order.client_order_id not in self._cancel_requested:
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
            if order is not None and order.is_reduce_only:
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
        if order is not None and order.is_reduce_only:
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_position_changed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self._exit_latched:
            self._reconcile_exit(*self._state())

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            if self._exit_latched:
                self._reconcile_exit(*self._state())

    def _submit_entry(self, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 固定现金目标经托管定量折为当前权益预算的倍率。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = float(self.config.entry_cash) / budget if budget > 0 else 1.0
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
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = FiveMacdModes(self.config)
        self._last_bar_ns = -1
        self._exit_latched = self._close_requested = False
        self._cancel_requested = set()
