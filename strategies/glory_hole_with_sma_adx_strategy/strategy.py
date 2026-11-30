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

STRATEGY_SLUG = "glory-hole-with-sma-adx-strategy"


class SmaWickAdxStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt
    adx_minimum: PositiveInt
    adx_length: PositiveInt
    di_length: PositiveInt
    price_source: str
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


def bar_price(source: str, opening: float, high: float, low: float, close: float) -> float:
    return {
        "open": opening, "high": high, "low": low, "close": close,
        "hl2": (high + low) / 2, "hlc3": (high + low + close) / 3,
        "ohlc4": (opening + high + low + close) / 4,
    }[source]


class WilderAverage:
    def __init__(self, length: int) -> None:
        self.length = length
        self.count = 0
        self.seed = 0.0
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        """用首个完整窗口作种子，随后以 1/窗口长度递推。"""
        if self.value is None:
            self.count += 1
            self.seed += sample
            if self.count == self.length:
                self.value = self.seed / self.length
        else:
            self.value += (sample - self.value) / self.length
        return self.value


class SmaWickAdxSignal:
    def __init__(self, settings: SmaWickAdxStrategyConfig) -> None:
        self.settings = settings
        self.values: deque[float] = deque(maxlen=settings.sma_length)
        self.previous: tuple[float,float,float] | None = None
        self.true_range = WilderAverage(settings.di_length)
        self.plus = WilderAverage(settings.di_length)
        self.minus = WilderAverage(settings.di_length)
        self.adx = WilderAverage(settings.adx_length)
        self.previous_di: tuple[float,float] | None = None
        self.sma: float | None = None

    def update(self, opening: float, high: float, low: float, close: float) -> int:
        """返回 +1/-1（影线穿过均线且 ADX 足够），其余返回 0。"""
        self.values.append(bar_price(self.settings.price_source, opening, high, low, close))
        previous = self.previous
        self.previous = (high,low,close)
        up, down = (high - previous[0], previous[1] - low) if previous is not None else (0,0)
        plus = self.plus.update(up if up > max(down, 0) else 0)
        minus = self.minus.update(down if down > max(up, 0) else 0)
        if previous is None:
            return 0
        true_range = self.true_range.update(max(high-low, abs(high-previous[2]), abs(low-previous[2])))
        if true_range is None or plus is None or minus is None:
            return 0
        if true_range > 0:
            self.previous_di = (100 * plus / true_range, 100 * minus / true_range)
        if self.previous_di is None:
            return 0
        positive, negative = self.previous_di
        adx = self.adx.update(100 * abs(positive-negative) / (positive+negative or 1))
        if len(self.values) < self.values.maxlen or adx is None or adx <= self.settings.adx_minimum:
            return 0
        self.sma = sum(self.values) / len(self.values)
        return int(low < self.sma < min(opening, close)) - int(max(opening,close) < self.sma < high)


class SmaWickAdxStrategy(Strategy):
    def __init__(self, config: SmaWickAdxStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.price_source not in {"open","high","low","close","hl2","hlc3","ohlc4"}:
            raise ValueError("Unknown bar price source")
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
        direction = self._signal.update(float(bar.open), float(bar.high), float(bar.low), price)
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
        self._signal = SmaWickAdxSignal(self.config)
        self._last_bar_ns = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
