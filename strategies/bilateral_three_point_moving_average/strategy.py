from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class FiniteVolumeSignal:
    """Reproduce the recursive Pine FVE value and persistent position state."""

    def __init__(self, *, period: int, factor: float) -> None:
        if period < 1:
            raise ValueError("Period must be positive")
        if not 0.0 <= factor <= 1.0:
            raise ValueError("Factor must be between zero and one")
        self.period = period
        self.factor = factor
        self.volumes: list[float] = []
        self.previous_hlc3: float | None = None
        self.n_res_values: list[float] = []
        self.position = 0

    def update(self, *, high: float, low: float, close: float, volume: float) -> int:
        """Process one completed bar and return the persistent Pine position."""
        hl2 = (high + low) / 2.0
        hlc3 = (high + low + close) / 3.0
        previous_hlc3 = self.previous_hlc3
        self.previous_hlc3 = hlc3
        self.volumes.append(volume)
        if len(self.volumes) > self.period:
            self.volumes.pop(0)
        if previous_hlc3 is None or len(self.volumes) < self.period:
            return self.position

        average_volume = sum(self.volumes) / self.period
        if average_volume == 0.0:
            return self.position
        money_flow = close - hl2 + hlc3 - previous_hlc3
        threshold = self.factor * close / 100.0
        if money_flow > threshold:
            directional_volume = volume
        elif money_flow < -threshold:
            directional_volume = -volume
        else:
            directional_volume = 0.0

        previous_result = self.n_res_values[-1] if self.n_res_values else 0.0
        result = previous_result + ((directional_volume / average_volume) / self.period) * 100.0
        self.n_res_values.append(result)
        if len(self.n_res_values) >= 3:
            if result > self.n_res_values[-2] and result > self.n_res_values[-3]:
                self.position = 1
            elif result < self.n_res_values[-2] and result < self.n_res_values[-3]:
                self.position = -1
        return self.position


class BilateralThreePointMovingAverageStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Completed daily-bar configuration for FMZ 440552."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    period: PositiveInt = 22
    factor: float = 0.3
    reverse: bool = False
    warmup_days: PositiveInt = 35
    max_total_exposure_fraction: PositiveFloat = 0.00008715


class BilateralThreePointMovingAverageStrategy(Strategy):
    """Maintain the FVE stance and reverse a fixed-size net position."""

    def __init__(self, config: BilateralThreePointMovingAverageStrategyConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.factor <= 1.0:
            raise ValueError("Factor must be between zero and one")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("Input bar interval must match signal_bar_spec")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._pending_side: int = 0

    def _new_signal(self) -> FiniteVolumeSignal:
        """Return clean recursive signal state for startup and resets."""
        return FiniteVolumeSignal(period=self.config.period, factor=self.config.factor)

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
        position = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        if self.config.reverse:
            position = -position
        if not allow_orders or self._has_pending_orders():
            return
        if self._pending_side:
            self._process_pending_side(bar.close.as_double())
            return
        if position != 0:
            self._submit_target(position, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already has an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_target(self, position: int, price: float) -> None:
        """Keep the source stance while closing opposing exposure before entry."""
        assert self.instrument is not None
        if position == 1:
            if self.portfolio.is_net_long(self.config.instrument_id):
                return
            if self.portfolio.is_net_short(self.config.instrument_id):
                self._close_for_reversal(1)
                return
        else:
            if self.portfolio.is_net_short(self.config.instrument_id):
                return
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._close_for_reversal(-1)
                return
        self._enter(position, price)

    def _close_for_reversal(self, position: int) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._pending_side = position

    def _process_pending_side(self, price: float) -> bool:
        if not self._pending_side or not self.portfolio.is_flat(self.config.instrument_id):
            return False
        position = self._pending_side
        self._pending_side = 0
        self._enter(position, price)
        return True

    def _enter(self, position: int, price: float) -> None:
        assert self.instrument is not None
        if not self.portfolio.is_flat(self.config.instrument_id):
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if position == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bilateral-three-point-moving-average",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="bilateral-three-point-moving-average",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._pending_side = 0
