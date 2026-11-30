from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import sqrt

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

STRATEGY_SLUG = "swing-hull-sonicr-ema-linear-regression-strategy"


class HullChannelRegressionStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_length: PositiveInt
    trend_ema_length: PositiveInt
    channel_length: PositiveInt
    slow_regression_length: PositiveInt
    entry_cash: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


def _wma(values: deque[float]) -> float:
    size = len(values)
    return sum(i * value for i, value in enumerate(values, 1)) / (size * (size + 1) / 2)


def _ema(previous: float | None, price: float, length: int) -> float:
    return price if previous is None else previous + 2 / (length + 1) * (price - previous)


def _regression_last(values: deque[float]) -> float | None:
    if len(values) < values.maxlen:
        return None
    size = len(values)
    center = (size - 1) / 2
    average = sum(values) / size
    numerator = sum((index - center) * price for index, price in enumerate(values))
    denominator = size * (size * size - 1) / 12
    return average + center * numerator / denominator


class HullChannelSignal:
    def __init__(self, config: HullChannelRegressionStrategyConfig) -> None:
        self.settings = config
        self.hull_full = deque(maxlen=config.hull_length)
        self.hull_half = deque(maxlen=config.hull_length // 2)
        self.hull_raw = deque(maxlen=int(sqrt(config.hull_length) + .5))
        self.fast_window = deque(maxlen=config.channel_length)
        self.slow_window = deque(maxlen=config.slow_regression_length)
        self.previous_close: float | None = None
        self.channel_high: float | None = None
        self.channel_low: float | None = None
        self.trend: float | None = None
        self.hull: float | None = None
        self.fast_regression: float | None = None
        self.slow_regression: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[int, bool, bool]:
        """返回（开仓方向，通道上方回落平多，通道下方回升平空）。"""
        settings = self.settings
        previous_close = self.previous_close
        previous_high, previous_low = self.channel_high, self.channel_low
        previous_hull = self.hull
        self.previous_close = close
        self.channel_high = _ema(previous_high, high, settings.channel_length)
        self.channel_low = _ema(previous_low, low, settings.channel_length)
        self.trend = _ema(self.trend, close, settings.trend_ema_length)
        self.hull_full.append(close)
        self.hull_half.append(close)
        if len(self.hull_full) == self.hull_full.maxlen:
            self.hull_raw.append(2 * _wma(self.hull_half) - _wma(self.hull_full))
            if len(self.hull_raw) == self.hull_raw.maxlen:
                self.hull = _wma(self.hull_raw)
        self.fast_window.append(close)
        self.slow_window.append(close)
        self.fast_regression = _regression_last(self.fast_window)
        self.slow_regression = _regression_last(self.slow_window)
        if self.fast_regression is None or self.slow_regression is None:
            return 0, False, False
        width = self.channel_high - self.channel_low
        close_long = (self.fast_regression - self.channel_high > 2 * width
                      and close < self.fast_regression and self.slow_regression > self.trend)
        close_short = (self.channel_low - self.fast_regression > 2 * width
                       and close > self.fast_regression and self.slow_regression < self.trend)
        if self.hull is None or previous_hull is None or previous_close is None:
            return 0, close_long, close_short
        if (self.hull > previous_hull and close > self.trend and previous_close < previous_high
                and self.slow_regression < self.channel_high and close > self.hull and self.channel_high > self.hull):
            return 1, close_long, close_short
        if (self.hull <= previous_hull and close < self.trend and previous_close > previous_low
                and self.slow_regression > self.channel_low and close < self.hull and self.channel_low < self.hull):
            return -1, close_long, close_short
        return 0, close_long, close_short


class HullChannelRegressionStrategy(Strategy):
    def __init__(self, config: HullChannelRegressionStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if min(config.hull_length, config.channel_length, config.slow_regression_length) < 2:
            raise ValueError("Hull, channel and regression windows must be at least two bars")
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
        direction, close_long, close_short = self._signal.update(float(bar.high), float(bar.low), price)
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
        if self._exit_latched:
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

        # 前一根留下的反手只在该次平仓事件中消费，下一根不追单。
        self._reversal = None
        if working or inflight:
            return
        side = None
        if direction and direction != self._blocked_direction:
            side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if positions:
            for position in positions:
                long_position = position.side == PositionSide.LONG
                opposing = side == (OrderSide.SELL if long_position else OrderSide.BUY)
                exit_signal = close_long if long_position else close_short
                if opposing or exit_signal:
                    # 同根退出与反向入场合并为实际平仓，归零后才能消费反向意图。
                    self._reversal = side if opposing else None
                    self.close_position(position, reduce_only=True)
            return
        if side is not None:
            self._blocked_direction = direction
            self._submit_entry(price, side)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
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
        self._blocked_direction = 1 if side == OrderSide.BUY else -1
        self._submit_entry(self._last_price, side)

    def _clear_exit(self) -> None:
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

    def _submit_entry(self, price: float, side: OrderSide) -> None:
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
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = HullChannelSignal(self.config)
        self._last_bar_ns = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
