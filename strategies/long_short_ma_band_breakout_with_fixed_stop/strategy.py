# 原逻辑作者 FWO。
from __future__ import annotations

import json
from collections import deque
from datetime import date, datetime, timezone
from math import exp
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId, PositionId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "long-short-ma-band-breakout-with-fixed-stop"


class MaPercentBandFixedStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    mode: str = 'long'
    average_type: str = 'ema'
    average_length: PositiveInt = 200
    upper_band_pct: PositiveFloat = 3.0
    lower_band_pct: PositiveFloat = 2.0
    source_stop_pct: PositiveFloat = 2.0
    start_date: str = '2018-01-01'
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 320
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Ema:
    def __init__(self,n:int) -> None:
        self.alpha=2/(n+1)
        self.value=None

    def update(self,value:float) -> float:
        self.value=value if self.value is None else self.value+self.alpha*(value-self.value)
        return self.value


class Sma:
    def __init__(self, length: int) -> None:
        self.values = deque(maxlen=length)

    def update(self, value: float | None) -> float | None:
        if value is not None:
            self.values.append(value)
        if len(self.values) == self.values.maxlen:
            return sum(self.values) / len(self.values)
        return None


class Signal:
    def __init__(self, config) -> None:
        if config.mode not in {"long", "short", "both"}:
            raise ValueError("Unknown trading mode")
        if config.average_type not in {"ema", "tema", "sma", "alma"}:
            raise ValueError("Unsupported moving average")
        if not 0 <= config.lower_band_pct < 100 or not 0 < config.source_stop_pct < 100:
            raise ValueError("Source bands or stop outside supported range")
        self.config = config
        self.start = date.fromisoformat(config.start_date)
        self.ema_chain = tuple(Ema(config.average_length) for _ in range(3))
        self.sma = Sma(config.average_length)
        self.values = deque(maxlen=config.average_length)
        center = .85 * (config.average_length - 1)
        scale = config.average_length / 6
        self.weights = tuple(exp(-.5 * ((i - center) / scale) ** 2) for i in range(config.average_length))
        self.position = None
        self.stop = None

    def average(self, price: float) -> float | None:
        kind = self.config.average_type
        if kind == "ema":
            return self.ema_chain[0].update(price)
        if kind == "tema":
            one = self.ema_chain[0].update(price)
            two = self.ema_chain[1].update(one)
            three = self.ema_chain[2].update(two)
            return 3 * (one - two) + three
        if kind == "sma":
            return self.sma.update(price)
        self.values.append(price)
        if len(self.values) == len(self.weights):
            # 原手写 ALMA 将权重索引零用于最新价，不能套用反向权重。
            return sum(weight * sample for weight, sample in zip(self.weights, reversed(self.values), strict=True)) / sum(self.weights)
        return None

    def observe_position(self, side, position) -> None:
        self.position = position

    def update(self, bar, historical: bool = False) -> int | None:
        close = bar.close.as_double()
        average = self.average(close)
        interval_ns = int(bar.bar_type.spec.timedelta.total_seconds()) * 1_000_000_000
        open_ns = (bar.ts_event - 1) // interval_ns * interval_ns
        day = datetime.fromtimestamp(open_ns // 1_000_000_000, tz=timezone.utc).date()
        if historical or average is None or day < self.start:
            return None
        c = self.config
        upper = average * (1 + c.upper_band_pct / 100)
        lower = average * (1 - c.lower_band_pct / 100)
        if self.position is not None:
            if float(self.position.avg_px_open) <= 0:
                return None
            if c.mode in {"long", "both"} and self.position.is_long and close < lower:
                return 0
            if c.mode in {"short", "both"} and not self.position.is_long and close > upper:
                return 0
            return None
        if c.mode in {"long", "both"} and close > upper:
            self.stop = close * (1 - c.source_stop_pct / 100)
            return 1
        if c.mode in {"short", "both"} and close < lower:
            self.stop = close * (1 + c.source_stop_pct / 100)
            return -1
        return None

    def protection_hit(self, position, bar) -> bool:
        if self.stop is None:
            return False
        return (bar.low.as_double() <= self.stop if position.is_long
                else bar.high.as_double() >= self.stop)

    def save(self) -> dict[str, bytes]:
        return {"source_stop": json.dumps(self.stop).encode()}

    def load(self, state: dict[str, bytes]) -> None:
        self.stop = json.loads(state.get("source_stop", b"null"))


class MaPercentBandFixedStop(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: MaPercentBandFixedStopConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None or self.instrument.is_inverse:
            self.log.error(f"Linear instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _signal(self, bar: Bar, historical: bool = False) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar, historical=historical)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data, historical=True)

    def _positions(self):
        return self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)

    def _working(self):
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return [order for order in (*orders, *inflight) if not order.is_closed]

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if bar.ts_event <= self._last_bar_ns:
            return
        target = self._signal(bar)
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        if target != self._rejected_target:
            self._rejected_target = None
        # 反手指令只在产生它的这根 K 线有效。
        self._deferred_entry = None
        # 显式全平信号与止损都持续到空仓，以保护尚在撤单中的部分成交。
        if position is not None and (self._stop_hit(position, bar) or target == 0):
            self._exit_latched = True

        orders = self._working()
        if self._opening is not None and not self._opening.is_closed:
            orders.append(self._opening)
        if orders:
            # 开仓市价单跨过一根完整 K 线仍未终结时尝试撤单，确认前继续计入预留。
            opening_orders = {order.client_order_id: order for order in orders if not order.is_reduce_only}
            for order in opening_orders.values():
                if not order.is_pending_cancel and order.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(order.client_order_id)
                    self.cancel_order(order)
            # 即使撤单尚未确认，也立即保护已成交的实际仓位；仅减仓单不重复提交。
            if self._exit_latched and position is not None and not any(order.is_reduce_only for order in orders):
                self.close_position(position, reduce_only=True)
            return
        self._cancel_requested.clear()
        if self._exit_latched:
            if position is not None:
                self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
        if target is None or target == side:
            return
        if position is not None:
            if target:
                self._deferred_entry = (position.id, target, price)
            self.close_position(position, reduce_only=True)
        elif target:
            self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        if self._positions() or self._working() or self._exit_latched:
            return
        position_id, target, price = self._deferred_entry
        if event.position_id != position_id:
            return
        self._deferred_entry = None
        self._enter(target, price)

    def _stop_hit(self, position, bar: Bar) -> bool:
        # 保护按实际成交均价重建，进程重启后也可计算。
        if self._signals.protection_hit(position, bar):
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        pct = self.config.stop_loss_pct
        if position.is_long:
            return bar.low.as_double() * 100 <= entry * (100 - pct)
        return bar.high.as_double() * 100 >= entry * (100 + pct)

    def _enter(self, target: int, price: float) -> None:
        if self._rejected_target == target:
            return
        quantity = self._qty(price)
        if quantity is None:
            self._rejected_target = target
            return
        self._opening_target = target
        self._opening = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(self._opening)

    def on_order_denied(self, event) -> None:
        if self._opening is not None and event.client_order_id == self._opening.client_order_id:
            self._rejected_target = self._opening_target

    def on_order_rejected(self, event) -> None:
        self.on_order_denied(event)

    def _qty(self, price: float):
        # 风控使用账户当前权益、实际持仓和未终结开仓订单的预留。
        instrument = self.instrument
        assert instrument is not None
        c = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [c.instrument_id], fallback_price=price,
            )
            multiplier = float(instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(c.instrument_id), error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(c.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals = Signal(self.config)
        self._last_bar_ns = -1
        self._deferred_entry: tuple[PositionId, int, float] | None = None
        self._opening = None
        self._opening_target: int | None = None
        self._rejected_target: int | None = None
        self._cancel_requested = set()
        self._exit_latched = False

    def on_save(self) -> dict[str, bytes]:
        return self._signals.save()

    def on_load(self, state: dict[str, bytes]) -> None:
        self._signals.load(state)
