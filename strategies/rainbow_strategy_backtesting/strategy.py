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

STRATEGY_SLUG = "rainbow-strategy-backtesting"


class RainbowRsiConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    average_length: PositiveInt
    displacement: PositiveInt
    exponential: bool
    rsi_filter: bool
    outer_rsi_length: PositiveInt
    outer_low: float
    outer_high: float
    middle_rsi_length: PositiveInt
    middle_low: float
    middle_high: float
    divergence: bool
    divergence_bars: PositiveInt
    divergence_rsi_length: PositiveInt
    atr_take_profit: bool
    take_atr_length: PositiveInt
    take_atr_multiple: float
    atr_stop: bool
    stop_atr_length: PositiveInt
    stop_atr_multiple: float
    percent_stop: bool
    source_stop_pct: float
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


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

class Mean:
    def __init__(self, length: int) -> None:
        self._values = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        return sum(self._values) / len(self._values) if len(self._values) == self._values.maxlen else None


class RainbowState:
    """返回入场方向以及平仓条件。信号锚按源码独立于实际成交更新。"""

    def __init__(self, cfg) -> None:
        self._cfg = cfg
        average = Ema if cfg.exponential else Mean
        self._ribbon = [average(cfg.average_length), *(average(cfg.displacement) for _ in range(6))]
        self._outer = WilderRsi(cfg.outer_rsi_length)
        self._middle = WilderRsi(cfg.middle_rsi_length)
        self._middle_prior = None
        self._div_rsi = [WilderRsi(cfg.divergence_rsi_length) for _ in range(3)]
        self._div_history = deque(maxlen=cfg.divergence_bars + 1)
        self._prior_div: tuple[bool | None, bool | None] = (None, None)
        self._div_side = 0
        self._div_price = 0.0
        self._direction = None
        self._anchor_side = 0
        self._anchor_price = 0.0
        self._take_atr = WilderAtr(cfg.take_atr_length)
        self._stop_atr = WilderAtr(cfg.stop_atr_length)

    def _trend(self, price: float) -> int:
        values = []
        for stage in self._ribbon:
            price = stage.update(price)
            if price is None:
                return 0
            values.append(price)
        # 七线全相等时源码先匹配上涨色。
        return 1 if values[0] == max(values) else -1 if values[0] == min(values) else 0

    @staticmethod
    def _divergence_pair(price_moved, rsi, prior, close_moved, close_rsi, close_prior, direction) -> bool | None:
        # 旧版布尔历史可能缺值，尚未观测到 False 时不制造首个背离转换。
        values = []
        for moved, value, old in ((price_moved, rsi, prior), (close_moved, close_rsi, close_prior)):
            values.append(False if not moved else None if value is None or old is None else direction * (value - old) > 0)
        return True if any(values) else None if None in values else False

    def _update_divergence(self, high: float, low: float, close: float):
        high_rsi, low_rsi, close_rsi = [rsi.update(price) for rsi, price in zip(self._div_rsi, (high, low, close))]
        self._div_history.append((high, low, close, high_rsi, low_rsi, close_rsi))
        bull = bear = None
        if len(self._div_history) == self._div_history.maxlen:
            p_high, p_low, p_close, p_high_rsi, p_low_rsi, p_close_rsi = self._div_history[0]
            bull = self._divergence_pair(
                low < p_low, low_rsi, p_low_rsi, close < p_close, close_rsi, p_close_rsi, 1,
            )
            bear = self._divergence_pair(
                high > p_high, high_rsi, p_high_rsi, close > p_close, close_rsi, p_close_rsi, -1,
            )
            ready = all(value is not None for value in (high_rsi, low_rsi, close_rsi))
            if ready and bull and self._prior_div[0] is False and close_rsi == min(high_rsi, low_rsi, close_rsi):
                self._div_side, self._div_price = 1, low
            if ready and bear and self._prior_div[1] is False and close_rsi == max(high_rsi, low_rsi, close_rsi):
                self._div_side, self._div_price = -1, high
        self._prior_div = bull, bear
        if not self._cfg.divergence or self._div_side * (close - self._div_price) < 0:
            self._div_side, self._div_price = 0, 0.0
        return high_rsi, low_rsi

    def update(self, high: float, low: float, close: float) -> tuple[int, bool]:
        cfg = self._cfg
        current = self._trend((high + low + close) / 3)
        previous, self._direction = self._direction, current
        outer = self._outer.update(close)
        previous_middle, self._middle_prior = self._middle_prior, self._middle.update(close)
        high_rsi, low_rsi = self._update_divergence(high, low, close)
        self._take_atr.update(high, low, close)
        self._stop_atr.update(high, low, close)
        normal = False
        if previous_middle is not None:
            outside_middle = previous_middle < cfg.middle_low or previous_middle > cfg.middle_high
            inside_middle = cfg.middle_low < previous_middle < cfg.middle_high
            aligned_divergence = current != 0 and current == self._div_side and high_rsi is not None and low_rsi is not None and high_rsi >= low_rsi
            normal = outer is not None and cfg.outer_low < outer < cfg.outer_high and outside_middle or aligned_divergence and inside_middle
        changed = previous is not None and previous != current
        direction = current if changed and (not cfg.rsi_filter or normal) else 0
        sideways = changed and current == 0
        filtered = changed and cfg.rsi_filter and direction == 0 and not sideways
        if direction:
            self._anchor_side, self._anchor_price = direction, close
        if sideways:
            self._anchor_side, self._anchor_price = 0, 0.0

        # 源 TP 先清空虚拟锚，SL 随后才计算；滤掉的趋势转换不清锚。
        move = self._anchor_side * (close - self._anchor_price)
        take = (cfg.atr_take_profit and self._anchor_side != 0 and self._anchor_side == current
                and self._take_atr.value is not None and move >= cfg.take_atr_multiple * self._take_atr.value)
        stop = False
        if self._anchor_side and not take:
            stop = (cfg.atr_stop and self._stop_atr.value is not None
                    and -move >= cfg.stop_atr_multiple * self._stop_atr.value)
            stop |= cfg.percent_stop and -move * 100 >= cfg.source_stop_pct * self._anchor_price
        if take or stop:
            self._anchor_side, self._anchor_price = 0, 0.0
        return direction, sideways or filtered or take or stop


class RainbowRsi(Strategy):
    def __init__(self, config: RainbowRsiConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not 0 <= config.outer_low < config.outer_high <= 100 or not 0 <= config.middle_low < config.middle_high <= 100:
            raise ValueError("invalid RSI thresholds")
        if not all(isfinite(value) and value > 0 for value in (config.take_atr_multiple, config.stop_atr_multiple)):
            raise ValueError("ATR multipliers must be positive and finite")
        if not 0 < config.source_stop_pct < 100 or config.displacement < 2:
            raise ValueError("invalid source percentage or displacement")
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
        direction, source_close = self._signal.update(high, low, price)
        if not allow_orders or self.instrument is None:
            return
        self._last_price = price
        positions, working, inflight = self._state()
        position = positions[0] if positions else None
        if self._pending is not None and bar.ts_event - self._pending[1] > self.config.bar_type.spec.timedelta.value:
            self._pending = None
        if position is not None and (source_close or self._stop_hit(position, price)):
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
        self._signal = RainbowState(self.config)
        self._last_bar_ns = -1
        self._last_price = 0.0
        self._pending: tuple[int, int] | None = None
        self._close_latched = self._close_requested = False
        self._cancel_requested = set()
