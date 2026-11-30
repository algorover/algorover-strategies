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

STRATEGY_SLUG = "ema-macd"


class EmaMacdTrendFlipStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    oscillator_fast: PositiveInt
    oscillator_slow: PositiveInt
    oscillator_sma: bool
    trend_fast: PositiveInt
    trend_slow: PositiveInt
    price_source: str
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


PRICE_FIELDS = ("open", "high", "low", "close", "hl2", "hlc3", "ohlc4", "hlcc4")


def _price_source(bar: Bar, field: str) -> float:
    """从同一根已完成 K 线取标准价格源。"""
    if field in ("open", "high", "low", "close"):
        return float(getattr(bar, field))
    high, low = float(bar.high), float(bar.low)
    if field == "hl2":
        return (high + low) / 2
    close = float(bar.close)
    if field == "hlc3":
        return (high + low + close) / 3
    if field == "hlcc4":
        return (high + low + 2 * close) / 4
    return (float(bar.open) + high + low + close) / 4


class MovingAverage:
    def __init__(self, length: int, simple: bool) -> None:
        self.simple = simple
        self.window = deque(maxlen=length)
        self.alpha = 2 / (length + 1)
        self.value: float | None = None

    def update(self, price: float) -> float | None:
        if self.simple:
            self.window.append(price)
            if len(self.window) == self.window.maxlen:
                self.value = sum(self.window) / len(self.window)
        else:
            self.value = price if self.value is None else self.value + self.alpha * (price - self.value)
        return self.value


class EmaMacdTrendSignal:
    def __init__(self, config: EmaMacdTrendFlipStrategyConfig) -> None:
        self.trend_fast = MovingAverage(config.trend_fast, False)
        self.trend_slow = MovingAverage(config.trend_slow, False)
        self.osc_fast = MovingAverage(config.oscillator_fast, config.oscillator_sma)
        self.osc_slow = MovingAverage(config.oscillator_slow, config.oscillator_sma)
        self.previous_spread: float | None = None
        self.oscillator: float | None = None

    def update(self, price: float) -> int:
        """返回 +1/-1（趋势 EMA 交叉与 MACD 线方向一致）或 0。"""
        spread = self.trend_fast.update(price) - self.trend_slow.update(price)
        previous = self.previous_spread
        self.previous_spread = spread
        fast, slow = self.osc_fast.update(price), self.osc_slow.update(price)
        self.oscillator = None if fast is None or slow is None else fast - slow
        if previous is None or self.oscillator is None:
            return 0
        if previous <= 0 < spread and self.oscillator > 0:
            return 1
        if previous >= 0 > spread and self.oscillator < 0:
            return -1
        return 0


class EmaMacdTrendFlipStrategy(Strategy):
    def __init__(self, config: EmaMacdTrendFlipStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.price_source not in PRICE_FIELDS:
            raise ValueError("price_source must name a standard OHLC series")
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
        direction = self._signal.update(_price_source(bar, self.config.price_source))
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
        if direction == 0 or direction == self._blocked_direction or working or inflight:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if positions:
            expected = PositionSide.LONG if direction > 0 else PositionSide.SHORT
            if all(position.side == expected for position in positions):
                return
            self._reversal = side
            for position in positions:
                self.close_position(position, reduce_only=True)
            return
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
        self._signal = EmaMacdTrendSignal(self.config)
        self._last_bar_ns = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
