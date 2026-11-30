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

STRATEGY_SLUG = "bullish-divergence-short-term-long-trade-finder"


class ConfirmedRsiDivergenceConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt
    pivot_left: PositiveInt
    bull_rsi_limit: float
    bear_rsi_limit: float
    bear_rsi_prior: float
    sell_rsi: float
    source_loss_pct: float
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



_QUARTER_NS = 15 * 60_000_000_000
_HOUR_NS = 4 * _QUARTER_NS
_PIVOT_RIGHT = 5


class ClosedHourRsi:
    """仅用完整四根 UTC 15 分钟收盘更新小时 RSI；不使用进行中小时。"""

    def __init__(self, rsi_length: int) -> None:
        self._rsi = WilderRsi(rsi_length)
        self._count = 0
        self._last_close_ns: int | None = None
        self.value: float | None = None

    def update(self, price: float, close_ns: int) -> float | None:
        if self._last_close_ns is not None and close_ns - self._last_close_ns != _QUARTER_NS:
            self._count = 0
            self.value = None
        self._last_close_ns = close_ns
        if close_ns % _HOUR_NS == _QUARTER_NS:
            self._count = 1
        elif self._count:
            self._count += 1
        if close_ns % _HOUR_NS == 0:
            self.value = self._rsi.update(price) if self._count == 4 else None
            self._count = 0
        return self.value


class DivergenceSignal:
    """确认后才登记枢轴。价格和 RSI 使用确认根，枢轴根只用于判定极值。"""

    def __init__(self, config: ConfirmedRsiDivergenceConfig) -> None:
        self._config = config
        self._rsi = WilderRsi(config.rsi_length)
        self._hourly = ClosedHourRsi(config.rsi_length)
        self._window: deque[float | None] = deque(maxlen=config.pivot_left + _PIVOT_RIGHT + 1)
        self._bar_index = -1
        self._last_low: tuple[int, float] | None = None
        self._last_high: tuple[int, float] | None = None
        self._qualified_lows: deque[float] = deque(maxlen=2)
        self._qualified_highs: deque[float] = deque(maxlen=2)

    def update(self, close: float, high: float, low: float, close_ns: int) -> tuple[int, bool, bool]:
        value = self._rsi.update(close)
        hourly = self._hourly.update(close, close_ns)
        enter, exit_long = self._confirm(value, close, high, low, hourly)
        return int(enter), exit_long, False

    def _confirm(self, value: float | None, close: float, high: float, low: float,
                 hourly: float | None) -> tuple[bool, bool]:
        self._bar_index += 1
        self._window.append(value)
        if value is None:
            return False, False
        exit_long = value > self._config.sell_rsi
        if len(self._window) < self._window.maxlen or any(rsi is None for rsi in self._window):
            return False, exit_long
        window = list(self._window)
        center = self._config.pivot_left
        pivot = window[center]
        left, right = window[:center], window[center + 1:]
        enter = False
        if pivot <= min(left) and pivot < min(right):
            previous, self._last_low = self._last_low, (self._bar_index, low)
            if value < self._config.bull_rsi_limit:
                self._qualified_lows.append(value)
                enter = bool(
                    previous is not None and 5 <= self._bar_index - previous[0] - 1 <= 50
                    and len(self._qualified_lows) == 2 and value > self._qualified_lows[0]
                    and low < previous[1] and close < previous[1] and hourly is not None and hourly < 40
                )
        if pivot >= max(left) and pivot > max(right):
            previous, self._last_high = self._last_high, (self._bar_index, high)
            if value > self._config.bear_rsi_limit:
                self._qualified_highs.append(value)
            # occurrence=1 即使本根不达门槛，也返回倒数第二个达标事件。
            if (previous is not None and 5 <= self._bar_index - previous[0] - 1 <= 50
                    and len(self._qualified_highs) == 2 and value < self._qualified_highs[0]
                    and high > previous[1] and window[-4] > self._config.bear_rsi_prior):
                exit_long = True
        return enter, exit_long


class ConfirmedRsiDivergence(Strategy):
    def __init__(self, config: ConfirmedRsiDivergenceConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.bar_type.spec.timedelta.value != 15 * 60_000_000_000:
            raise ValueError("This strategy requires 15-minute bars")
        if not 0 < config.source_loss_pct < 100:
            raise ValueError("source_loss_pct must be between 0 and 100")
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
        self._last_price = price
        direction, close_long, close_short = self._signal.update(price, float(bar.high), float(bar.low), bar.ts_event)
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        stop_hit = any(self._stop_hit(position, price) for position in positions)
        if stop_hit:
            self._blocked_direction = direction
            self._exit_latched = True
            self._reversal = None
        side = None
        if direction and direction != self._blocked_direction:
            side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if positions and not self._exit_latched:
            position = positions[0]
            long_position = position.side == PositionSide.LONG
            opposing = side == (OrderSide.SELL if long_position else OrderSide.BUY)
            exit_signal = close_long if long_position else close_short
            if opposing or exit_signal:
                self._exit_latched = True
                self._reversal = side if opposing else None
                self._reversal_ts = bar.ts_event
        if self._exit_latched:
            if self._reversal is not None and bar.ts_event - self._reversal_ts > self.config.bar_type.spec.timedelta.value:
                self._reversal = None
            if working or inflight:
                # 部分成交后先撤未成交入场，终结后根据真实仓位提交只减仓订单。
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
            self._clear_exit()

        if positions or working or inflight:
            return
        if side is not None:
            self._blocked_direction = direction
            self._submit_entry(price, side)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            # 源止损是严格小于，托管保护仍按独立的包含边界生效。
            return price < entry * (1 - self.config.source_loss_pct / 100) or price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._reversal is None:
            return
        instrument_id = self.config.instrument_id
        if (
            self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ):
            return
        side = self._reversal
        self._reversal = None
        self._clear_exit()
        self._blocked_direction = 1 if side == OrderSide.BUY else -1
        self._submit_entry(self._last_price, side)

    def _clear_exit(self) -> None:
        self._reversal = None
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if self._exit_latched and order is not None and order.is_reduce_only:
            # 终结的拒单释放平仓门闩，下根按真实剩余仓位重试。
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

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
        self._signal = DivergenceSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
