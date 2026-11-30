from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar, BarType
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


def weighted_moving_average(values: tuple[float, ...]) -> float:
    """Return a Pine-style WMA where the newest value has the largest weight."""
    if not values:
        raise ValueError("values must not be empty")
    weighted_sum = sum((index + 1) * value for index, value in enumerate(values))
    weight_sum = len(values) * (len(values) + 1) / 2
    return weighted_sum / weight_sum


def cmo_value(closes: tuple[float, ...], length: int) -> float | None:
    """Calculate the exact normalized close momentum used by the FMZ source."""
    if length < 1:
        raise ValueError("length must be positive")
    if len(closes) < length + 1:
        return None
    window = closes[-(length + 1) :]
    absolute_change_sum = sum(abs(window[index] - window[index - 1]) for index in range(1, len(window)))
    if absolute_change_sum == 0.0:
        return None
    return 100.0 * (window[-1] - window[0]) / absolute_change_sum


class CmoWmaSignalState:
    """Maintain the Pine series state and emit the current desired position side."""

    def __init__(self, cmo_length: int, wma_length: int, reverse: bool = False) -> None:
        if cmo_length < 1 or wma_length < 1:
            raise ValueError("indicator lengths must be positive")
        self.cmo_length = cmo_length
        self.wma_length = wma_length
        self.reverse = reverse
        self._closes: deque[float] = deque(maxlen=cmo_length + 1)
        self._cmo_values: deque[float | None] = deque(maxlen=wma_length)

    def update(self, close: float) -> int | None:
        """Return 1 for long, -1 for short, or None while the series is unavailable."""
        self._closes.append(close)
        current_cmo = cmo_value(tuple(self._closes), self.cmo_length)
        self._cmo_values.append(current_cmo)
        if len(self._cmo_values) < self.wma_length or any(
            value is None for value in self._cmo_values
        ):
            return None
        values = tuple(value for value in self._cmo_values if value is not None)
        smoothed_cmo = weighted_moving_average(values)
        side = 1 if current_cmo > smoothed_cmo else -1
        return -side if self.reverse else side

    def reset(self) -> None:
        self._closes.clear()
        self._cmo_values.clear()


class CmoWmaMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cmo_length: PositiveInt = 9
    wma_length: PositiveInt = 9
    reverse: bool = False
    warmup_days: PositiveInt = 30


class CmoWmaMomentum(Strategy):
    """Trade the desired side from normalized close momentum and its WMA.

    FMZ strategy 433583 uses daily bars. Once both series are available, CMO
    above its WMA selects long and CMO at or below its WMA selects short. The
    optional reverse input flips those sides. The strategy remains in the
    selected side and reverses with market orders when the signal changes.
    """

    def __init__(self, config: CmoWmaMomentumConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = CmoWmaSignalState(
            int(config.cmo_length),
            int(config.wma_length),
            bool(config.reverse),
        )
        self._pending_flip: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._signals.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        side = self._signals.update(bar.close.as_double())
        if side is not None:
            self._pending_flip = side
        if self._pending_flip is None or self._cancel_conflicting_orders(self._pending_flip):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (self._pending_flip == 1 and is_long) or (self._pending_flip == -1 and is_short):
            self._pending_flip = None
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        # 仅在真实空仓且无未完成订单时，以最新快照计算反向开仓量。
        if self._enter(OrderSide.BUY if self._pending_flip == 1 else OrderSide.SELL, bar.close.as_double()):
            self._pending_flip = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _cancel_conflicting_orders(self, desired: int) -> bool:
        """按最新方向撤过期开仓单，退出单保留到成交或撤单终态。"""
        trade_id = self.config.instrument_id
        has_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*orders, *inflight)}.values())
        for order in pending:
            if order.is_reduce_only:
                continue
            if (order.side != side or has_position) and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """通过共享 V3 sizing 计算开仓量；平仓路径继续使用实际持仓量。"""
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
            emit_order_sizing_rejection(strategy_slug="cmo-wma-momentum", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="cmo-wma-momentum",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._pending_flip = None
