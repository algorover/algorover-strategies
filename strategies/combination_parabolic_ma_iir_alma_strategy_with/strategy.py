from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import exp, floor, tan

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

STRATEGY_SLUG = "combination-parabolic-ma-iir-alma-strategy-with"


class IirAlmaCrossLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt
    fast_minutes: PositiveInt
    slow_length: PositiveInt
    slow_minutes: PositiveInt
    alma_length: PositiveInt
    alma_offset: float
    alma_sigma: PositiveInt
    entry_cash: float
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class IirFilter:
    """三阶递推，前三根直接取价格作为历史初值。"""

    def __init__(self, length: int) -> None:
        cutoff = 2 * tan(3.14159 / length)
        sq, cube = cutoff**2, cutoff**3
        normalizer = 8 + 8*cutoff + 4*sq + cube
        self._weight = cube / normalizer
        self._feedback = (
            (24 + 8*cutoff - 4*sq - 3*cube)/normalizer,
            (-24 + 8*cutoff + 4*sq - 3*cube)/normalizer,
            (8 - 8*cutoff + 4*sq - cube)/normalizer,
        )
        self._inputs: deque[float] = deque(maxlen=3)
        self._outputs: deque[float] = deque(maxlen=3)
        self.value: float | None = None

    def update(self, price: float) -> float:
        if len(self._inputs) < 3:
            value = price
        else:
            oldest, second, latest = self._inputs
            feedback = sum(weight*old for weight,old in zip(self._feedback,reversed(self._outputs),strict=True))
            value = self._weight * (price + oldest + 3*(second + latest)) + feedback
        self._inputs.append(price)
        self._outputs.append(value)
        self.value = value
        return value


class IirAlmaSignal:
    """快 IIR 上穿其 ALMA 且慢 IIR 上升才开多，反穿平多。"""

    def __init__(self, config: IirAlmaCrossLongConfig) -> None:
        minutes = config.bar_type.spec.timedelta.total_seconds()/60
        fast_window = floor(config.fast_length * config.fast_minutes / minutes + .5)
        slow_window = floor(config.slow_length * config.slow_minutes / minutes + .5)
        if min(fast_window, slow_window) < 2:
            raise ValueError("Effective IIR window must be at least two bars")
        self._fast = IirFilter(fast_window)
        self._slow = IirFilter(slow_window)
        self._window: deque[float] = deque(maxlen=config.alma_length)
        center = config.alma_offset * (config.alma_length-1)
        width = config.alma_length / config.alma_sigma
        self._weights = tuple(exp(-((i-center)/width)**2/2) for i in range(config.alma_length))
        self._weight_total = sum(self._weights)
        if not self._weight_total:
            raise ValueError("ALMA weights underflow")
        self._previous_edge: float | None = None

    def update(self, price: float) -> tuple[int, bool, bool]:
        fast = self._fast.update(price)
        previous_slow = self._slow.value
        slow = self._slow.update(price)
        self._window.append(fast)
        if len(self._window) < self._window.maxlen:
            return 0, False, False
        alma = sum(value*weight for value,weight in zip(self._window,self._weights,strict=True))/self._weight_total
        edge = fast-alma
        previous, self._previous_edge = self._previous_edge, edge
        if previous is None:
            return 0, False, False
        return int(previous <= 0 < edge and previous_slow is not None and slow > previous_slow), previous >= 0 > edge, False


class IirAlmaCrossLong(Strategy):
    def __init__(self, config: IirAlmaCrossLongConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not 0 <= config.alma_offset <= .99 or config.alma_sigma < 1:
            raise ValueError("Invalid ALMA weight parameters")
        if not 0 < config.bar_type.spec.timedelta.total_seconds() < 86400:
            raise ValueError("IIR scaling requires intraday time bars")
        if not isfinite(config.entry_cash) or config.entry_cash <= 0:
            raise ValueError("Entry cash must be positive and finite")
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
        direction, close_long, close_short = self._signal.update(price)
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
        self._signal = IirAlmaSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
