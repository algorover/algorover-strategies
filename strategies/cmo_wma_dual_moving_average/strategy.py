from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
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


def weighted_moving_average(values: list[float | None], length: int) -> float | None:
    """Return Pine-compatible WMA after a complete non-null window exists."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    if any(value is None for value in window):
        return None
    denominator = length * (length + 1) / 2.0
    return sum(
        value * weight
        for weight, value in enumerate(window, start=1)
        if value is not None
    ) / denominator


def normalized_momentum(closes: list[float], length: int) -> float | None:
    """Return the source formula: net change divided by mean absolute change."""
    if length < 1:
        raise ValueError("Momentum length must be positive")
    if len(closes) < length + 1:
        return None
    changes = [
        abs(closes[index] - closes[index - 1])
        for index in range(len(closes) - length, len(closes))
    ]
    denominator = sum(changes)
    if denominator == 0.0:
        return None
    return 100.0 * (closes[-1] - closes[-length - 1]) / denominator


class CmoWmaSignal:
    """Track the FMZ normalized momentum, WMA zones, and persistent position state."""

    def __init__(
        self,
        *,
        length: int,
        length_wma: int,
        buy_zone: float,
        sell_zone: float,
        reverse: bool,
    ) -> None:
        if length < 1 or length_wma < 1:
            raise ValueError("Indicator lengths must be positive")
        if sell_zone >= buy_zone:
            raise ValueError("sell_zone must be below buy_zone")
        self.length = length
        self.length_wma = length_wma
        self.buy_zone = buy_zone
        self.sell_zone = sell_zone
        self.reverse = reverse
        self.closes: deque[float] = deque(maxlen=length + 1)
        self.normalized_values: deque[float | None] = deque(maxlen=length_wma)
        self.position = 0

    def update(self, close: float) -> str | None:
        """Return the persistent desired side once either WMA zone is reached."""
        self.closes.append(close)
        value = normalized_momentum(list(self.closes), self.length)
        self.normalized_values.append(value)
        average = weighted_moving_average(list(self.normalized_values), self.length_wma)
        if average is not None:
            if average > self.buy_zone:
                self.position = 1
            elif average < self.sell_zone:
                self.position = -1
        effective_position = -self.position if self.reverse else self.position
        if effective_position == 1:
            return "LONG"
        if effective_position == -1:
            return "SHORT"
        return None


class CmoWmaDualMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 440005 CMO and WMA execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    length: PositiveInt = 9
    length_wma: PositiveInt = 9
    buy_zone: float = 60.0
    sell_zone: float = -60.0
    reverse: bool = False
    warmup_days: PositiveInt = 1


class CmoWmaDualMovingAverage(Strategy):
    """Maintain the FMZ zone-selected long or short position on hourly bars."""

    def __init__(self, config: CmoWmaDualMovingAverageConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()

    def _new_signal(self) -> CmoWmaSignal:
        """Return fresh indicator and position state for startup and resets."""
        return CmoWmaSignal(
            length=self.config.length,
            length_wma=self.config.length_wma,
            buy_zone=self.config.buy_zone,
            sell_zone=self.config.sell_zone,
            reverse=self.config.reverse,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        side = self.signal.update(bar.close.as_double())
        if allow_orders and side is not None:
            if self._cancel_conflicting_orders(side):
                return
            self._enter(side, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _cancel_conflicting_orders(self, side: str) -> bool:
        """先撤过期增仓单，再等待异步撤单或退出单确认。"""
        trade_id = self.config.instrument_id
        has_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
        desired_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*orders, *inflight)}.values())
        for order in pending:
            if order.is_reduce_only:
                continue
            if (order.side != desired_side or has_position) and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: str, price: float) -> None:
        """反手先按实际仓位 reduce-only 平仓，确认空仓后重新计算开仓量。"""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """显式传入当前权益、持仓敞口和挂单敞口，执行合约单位校验。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="cmo-wma-dual-moving-average", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="cmo-wma-dual-moving-average", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
            "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure,
        })
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self.instrument = None
        self.signal = self._new_signal()
