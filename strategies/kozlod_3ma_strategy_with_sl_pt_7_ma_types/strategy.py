# 原始逻辑作者：Kozlod。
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

STRATEGY_SLUG = "kozlod-3ma-strategy-with-sl-pt-7-ma-types"


class ThreeAverageTrendStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    average_kind: str
    short_length: PositiveInt
    medium_length: PositiveInt
    long_length: PositiveInt
    short_source: str
    medium_source: str
    long_source: str
    source_stop_pct: float
    source_profit_pct: float
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class StreamingAverage:
    def __init__(self, kind: str, length: int) -> None:
        self.kind = kind
        self.values: deque[tuple[float, float]] = deque(maxlen=length)
        self.length = length
        self.smoothed: float | None = None

    def update(self, value: float, volume: float) -> float | None:
        """输入一个价量样本，未达到窗口或成交量为零时返回 None。"""
        self.values.append((value, volume))
        if self.kind == "EMA":
            if self.smoothed is None:
                self.smoothed = value
            else:
                self.smoothed += 2 / (self.length + 1) * (value - self.smoothed)
            return self.smoothed
        if len(self.values) < self.length:
            return None
        if self.kind == "VWMA":
            weight = sum(volume for _, volume in self.values)
            return sum(price * volume for price, volume in self.values) / weight if weight else None
        if self.kind == "WMA":
            weight = self.length * (self.length + 1) / 2
            return sum(i * price for i, (price, _) in enumerate(self.values, 1)) / weight
        average = sum(price for price, _ in self.values) / self.length
        if self.kind == "RMA":
            self.smoothed = average if self.smoothed is None else self.smoothed + (value - self.smoothed) / self.length
            return self.smoothed
        return average


def bar_price(source: str, opening: float, high: float, low: float, close: float) -> float:
    return {
        "open": opening, "high": high, "low": low, "close": close,
        "hl2": (high + low) / 2, "hlc3": (high + low + close) / 3,
        "ohlc4": (opening + high + low + close) / 4,
    }[source]

def crossing(previous: float | None, current: float | None) -> tuple[bool, bool]:
    if previous is None or current is None:
        return False, False
    return previous <= 0 < current, previous >= 0 > current



class ExtendedAverage:
    def __init__(self, kind: str, length: int) -> None:
        self.kind = kind
        base_kind = {"HMA": "WMA", "SMMA": "RMA", "DEMA": "EMA"}.get(kind, kind)
        self.primary = StreamingAverage(base_kind, length)
        self.auxiliary = self.output = None
        if kind == "HMA":
            self.auxiliary = StreamingAverage("WMA", length // 2)
            self.output = StreamingAverage("WMA", int(sqrt(length) + .5))
        elif kind == "DEMA":
            self.auxiliary = StreamingAverage("EMA", length)

    def update(self, value: float, volume: float) -> float | None:
        """返回基础均线，或按两级均线计算 Hull/DEMA。"""
        base = self.primary.update(value, volume)
        if self.kind == "HMA":
            half = self.auxiliary.update(value, volume)
            return self.output.update(2 * half - base, volume) if base is not None and half is not None else None
        if self.kind == "DEMA":
            assert base is not None
            return 2 * base - self.auxiliary.update(base, volume)
        return base


class TrendFilteredCrossSignal:
    def __init__(self, settings: ThreeAverageTrendStrategyConfig) -> None:
        self.settings = settings
        self.short = ExtendedAverage(settings.average_kind, settings.short_length)
        self.medium = ExtendedAverage(settings.average_kind, settings.medium_length)
        self.long = ExtendedAverage(settings.average_kind, settings.long_length)
        self.spread: float | None = None
        self.previous_direction = self.active_direction = 0
        self.trade_price: float | None = None
        self.trigger_direction = 0

    def update(self, opening: float, high: float, low: float, close: float, volume: float) -> tuple[int, bool, bool]:
        """返回（入场方向，平多，平空），源止盈止损依据前一信号的下一根开盘。"""
        settings = self.settings
        short = self.short.update(bar_price(settings.short_source, opening, high, low, close), volume)
        medium = self.medium.update(bar_price(settings.medium_source, opening, high, low, close), volume)
        long = self.long.update(bar_price(settings.long_source, opening, high, low, close), volume)
        spread = short - medium if short is not None and medium is not None else None
        above, below = crossing(self.spread, spread)
        self.spread = spread
        direction = 0
        if medium is not None and long is not None:
            direction = int(above and medium > long) - int(below and medium < long)

        # 两根历史信号与实际成交互相独立。源参考价仅在出现新的方向时重置。
        if self.trigger_direction and self.trigger_direction != self.previous_direction:
            self.trade_price = opening
        elif not self.active_direction:
            self.trade_price = None
        exit_signal = self._source_exit(close)
        close_long = exit_signal and self.active_direction > 0
        close_short = exit_signal and self.active_direction < 0
        self.previous_direction = self.active_direction
        self.active_direction = direction or (0 if exit_signal else self.active_direction)
        self.trigger_direction = direction
        return direction, close_long, close_short

    def _source_exit(self, close: float) -> bool:
        if not self.active_direction or self.trade_price is None:
            return False
        gain = self.active_direction * (close - self.trade_price)
        stop = self.settings.source_stop_pct
        profit = self.settings.source_profit_pct
        return (stop > 0 and gain <= -self.trade_price * stop / 100
                or profit > 0 and gain >= self.trade_price * profit / 100)


class ThreeAverageTrendStrategy(Strategy):
    def __init__(self, config: ThreeAverageTrendStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.average_kind not in {"SMA","EMA","WMA","VWMA","HMA","SMMA","DEMA"}:
            raise ValueError("Unknown moving average algorithm")
        if config.medium_length < 2 or config.long_length < 3 or (config.average_kind == "HMA" and config.short_length < 2):
            raise ValueError("Moving average length is below the algorithm's minimum")
        sources = {config.short_source, config.medium_source, config.long_source}
        if not sources <= {"open","high","low","close","hl2","hlc3","ohlc4"}:
            raise ValueError("Unknown bar price source")
        if any(not isfinite(value) or value < 0 for value in (config.source_stop_pct, config.source_profit_pct)):
            raise ValueError("Source exit percentages must be nonnegative")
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
        direction, close_long, close_short = self._signal.update(float(bar.open), float(bar.high), float(bar.low), price, float(bar.volume))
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
        self._signal = TrendFilteredCrossSignal(self.config)
        self._last_bar_ns = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
