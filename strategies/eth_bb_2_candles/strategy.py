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

STRATEGY_SLUG = "eth-bb-2-candles"


class EthTwoCandleTrendConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    basis_length: PositiveInt
    trend_length: PositiveInt
    atr_length: PositiveInt
    atr_multiplier: float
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



_ROOT_NS = 300_000_000_000
_TREND_NS = 6 * _ROOT_NS


class TwoCandleSignal:
    """只在第六根 5 分钟线收完时比较新、旧的 30 分钟投影。"""

    def __init__(self, config: EthTwoCandleTrendConfig) -> None:
        self._closes: deque[float] = deque(maxlen=config.basis_length)
        self._ema = Ema(config.trend_length)
        self._atr = WilderAtr(config.atr_length)
        self._multiple = config.atr_multiplier
        self._prior_body = 0.0
        self._last_ts: int | None = None
        self._count = 0

    def update(self, opening: float, high: float, low: float, close: float, ts: int) -> tuple[int, float | None]:
        if self._last_ts is not None and ts - self._last_ts != _ROOT_NS:
            self._count = 0
        self._last_ts = ts
        phase = ts % _TREND_NS
        if phase == _ROOT_NS:
            self._count = 1
        elif self._count and ts % _ROOT_NS == 0:
            self._count += 1
        previous_body, self._prior_body = self._prior_body, close - opening
        self._closes.append(close)
        self._atr.update(high, low, close)
        if phase != 0 or self._count != 6:
            return 0, None
        old = self._ema.value
        now = self._ema.update(close)
        if old is None or len(self._closes) != self._closes.maxlen or self._atr.value is None:
            return 0, None
        basis = sum(self._closes) / len(self._closes)
        if not low <= basis <= high:
            return 0, None
        long = close > now > old and previous_body > 0 and self._prior_body > 0
        short = close < now < old and previous_body < 0 and self._prior_body < 0
        direction = int(long) - int(short)
        return direction, basis - direction * self._atr.value * self._multiple if direction else None


class EthTwoCandleTrend(Strategy):
    def __init__(self, config: EthTwoCandleTrendConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.bar_type.spec.timedelta.value != _ROOT_NS:
            raise ValueError("This strategy requires five-minute bars")
        if not isfinite(config.atr_multiplier) or config.atr_multiplier <= 0:
            raise ValueError("ATR multiplier must be positive and finite")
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
        direction, trigger = self._signal.update(
            float(bar.open), float(bar.high), float(bar.low), price, bar.ts_event,
        )
        if not allow_orders or self.instrument is None:
            return
        self._last_price = price
        positions, working, inflight = self._state()
        position = positions[0] if positions else None
        if self._pending is not None and bar.ts_event - self._pending[2] > _ROOT_NS:
            self._pending = None
        if position is not None and self._stop_hit(position, price):
            self._close_latched = True
            self._pending = None
        elif direction and trigger is not None and not self._close_latched:
            position_direction = self._direction(position) if position is not None else 0
            if position_direction == direction:
                self._protection = direction, trigger
            else:
                self._pending = direction, trigger, bar.ts_event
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
        stops = [o for o in working if "source-exit" in (getattr(o, "tags", None) or ())]
        if self._close_latched:
            for order in working:
                if not order.is_reduce_only or order in stops:
                    self._cancel(order)
            if working or inflight:
                return
            if position is not None:
                if not self._close_requested:
                    self._close_requested = True
                    self.close_position(position, reduce_only=True)
                return
            self._protection = None
            self._close_latched = self._close_requested = False

        if position is None:
            for order in stops:
                self._cancel(order)
            if not working and not inflight and self._pending is not None:
                direction, trigger, _ = self._pending
                self._pending = None
                self._protection = direction, trigger
                side = OrderSide.BUY if direction > 0 else OrderSide.SELL
                self._submit_entry(self._last_price, side)
            return

        if self._protection is None or self._protection[0] != self._direction(position):
            return
        direction, trigger = self._protection
        rounded = self.instrument.make_price(trigger)
        if stops:
            for order in stops:
                if order.trigger_price != rounded or order.leaves_qty != position.quantity:
                    self._cancel(order)
            return
        if any(order.is_reduce_only for order in (*working, *inflight)):
            return
        if trigger <= 0 or (self._last_price - float(rounded)) * direction <= 0:
            # 新止损已经越过触发价时，按市价阶段处置，先等剩余开仓撤单。
            self._close_latched = True
            self._reconcile()
            return
        self.submit_order(self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if direction > 0 else OrderSide.BUY,
            quantity=position.quantity,
            trigger_price=rounded,
            reduce_only=True,
            tags=["source-exit"],
        ))

    def on_position_opened(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self._last_price > 0:
            self._reconcile()

    def on_position_changed(self, event) -> None:
        self.on_position_opened(event)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._protection = None
        self._close_latched = True
        self._reconcile()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only and "source-exit" not in (order.tags or ()):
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
            self._close_latched = True
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_save(self) -> dict[str, bytes]:
        """持久化源方向和止损锚点，重启后可以在新根线恢复保护。"""
        if self._protection is None:
            return {}
        direction, trigger = self._protection
        return {"source_stop": f"{direction} {trigger!r}".encode("ascii")}

    def on_load(self, state: dict[str, bytes]) -> None:
        if "source_stop" not in state:
            return
        side, value = state["source_stop"].decode("ascii").split()
        direction, trigger = int(side), float(value)
        if direction not in (-1, 1) or not isfinite(trigger):
            raise ValueError("Invalid saved source stop")
        self._protection = direction, trigger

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
        self._signal = TwoCandleSignal(self.config)
        self._last_bar_ns = -1
        self._last_price = 0.0
        self._pending: tuple[int, float, int] | None = None
        self._protection: tuple[int, float] | None = None
        self._close_latched = self._close_requested = False
        self._cancel_requested = set()
