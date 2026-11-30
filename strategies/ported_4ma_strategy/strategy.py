# 原始逻辑作者：SeaSide420。
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite, sqrt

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

STRATEGY_SLUG = "ported-4ma-strategy"


class HullWeightedAverageStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_length: PositiveInt
    volume_length: PositiveInt
    base_length: PositiveInt
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


def _weighted_average(values: deque[float]) -> float:
    length = len(values)
    return sum(index * value for index, value in enumerate(values, 1)) / (length * (length + 1) / 2)


class HullWeightedSignal:
    def __init__(self, hull_length: int, volume_length: int, base_length: int) -> None:
        # 旧版整型输入除以整型 2 后先截断，再进入均线长度。
        self.hull_half = deque(maxlen=hull_length // 2)
        self.hull_full = deque(maxlen=hull_length)
        self.hull_raw = deque(maxlen=int(sqrt(hull_length) + 0.5))
        self.volume_bars = deque(maxlen=volume_length)
        self.base_prices = deque(maxlen=base_length)
        self.hull: float | None = None
        self.vwma: float | None = None
        self.base: float | None = None

    def update(self, close: float, volume: float) -> int:
        """返回 +1（上涨且介于两均线之间）、-1（下跌且介于两均线之间）或 0。"""
        self.hull_half.append(close)
        self.hull_full.append(close)
        self.volume_bars.append((close, volume))
        self.base_prices.append(close)
        if len(self.hull_full) == self.hull_full.maxlen:
            self.hull_raw.append(2 * _weighted_average(self.hull_half) - _weighted_average(self.hull_full))
        previous = self.hull
        if len(self.hull_raw) == self.hull_raw.maxlen:
            self.hull = _weighted_average(self.hull_raw)
        if len(self.base_prices) == self.base_prices.maxlen:
            self.base = _weighted_average(self.base_prices)
        total = sum(item[1] for item in self.volume_bars)
        self.vwma = None
        if len(self.volume_bars) == self.volume_bars.maxlen and total > 0:
            self.vwma = sum(price * volume for price, volume in self.volume_bars) / total
        if previous is None or self.hull is None or self.base is None or self.vwma is None:
            return 0
        if previous < self.hull and self.vwma < self.hull < self.base:
            return 1
        if previous > self.hull and self.base < self.hull < self.vwma:
            return -1
        return 0


class HullWeightedAverageStrategy(Strategy):
    def __init__(self, config: HullWeightedAverageStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.hull_length < 2:
            raise ValueError("hull_length must leave at least one bar in the half-length average")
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
        volume = float(bar.volume)
        if not isfinite(volume) or volume < 0:
            return
        direction = self._signal.update(price, volume)
        if not allow_orders or self.instrument is None:
            return

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        stop_hit = any(self._stop_hit(position, price) for position in positions)
        if stop_hit:
            self._exit_latched = True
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

        if direction == 0 or working or inflight:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if positions:
            expected = PositionSide.LONG if direction > 0 else PositionSide.SHORT
            for position in positions:
                if position.side != expected:
                    # 源规则要求在信号评估时没有开仓交易才能入场；本次只退出。
                    self.close_position(position, reduce_only=True)
            return
        self._submit_entry(price, side)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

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
        self._signal = HullWeightedSignal(self.config.hull_length, self.config.volume_length, self.config.base_length)
        self._last_bar_ns = -1
        self._cancel_requested = set()
        self._clear_exit()
