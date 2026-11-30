from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _MovingAverage:
    """Compute Pine v3 SMA or EMA values from a close series."""

    def __init__(self, period: int, exponential: bool) -> None:
        self._period = period
        self._exponential = exponential
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        self._values.append(close)
        if self.value is None:
            if len(self._values) == self._period:
                self.value = sum(self._values) / self._period
            return
        if self._exponential:
            alpha = 2.0 / (self._period + 1.0)
            self.value = alpha * close + (1.0 - alpha) * self.value
        else:
            self.value = sum(self._values) / self._period


class _CommodityChannelIndex:
    """Compute Pine v3 CCI over close values with a zero-deviation guard."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self._values.maxlen:
            self.value = None
            return
        mean = sum(self._values) / len(self._values)
        deviation = sum(abs(value - mean) for value in self._values) / len(self._values)
        self.value = 0.0 if deviation == 0.0 else (close - mean) / (0.015 * deviation)


def _signal_state(
    short_ma: float,
    medium_ma: float,
    long_ma: float,
    cci: float,
) -> tuple[OrderSide | None, bool, bool]:
    """Return ``(entry_side, exit_long, exit_short)`` for one closed bar."""
    entry_side = None
    if short_ma > medium_ma and short_ma > long_ma and cci > 0.0:
        entry_side = OrderSide.BUY
    elif short_ma < medium_ma and short_ma < long_ma and cci < 0.0:
        entry_side = OrderSide.SELL
    return entry_side, short_ma < medium_ma, short_ma > medium_ma


class CciEmaScalpingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    exponential: bool = True
    short_ma_period: PositiveInt = 10
    medium_ma_period: PositiveInt = 21
    long_ma_period: PositiveInt = 50
    cci_period: PositiveInt = 200
    take_profit_ticks: int = 1000
    stop_loss_ticks: int = 200
    trailing_stop_ticks: int = 200
    trailing_offset_ticks: int = 0
    fixed_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 17


class CciEmaScalpingStrategy(Strategy):
    """Trade the FMZ close-based CCI and moving-average regime.

    FMZ strategy 440550 exposes four risk-management inputs, but its exit calls
    are commented out. The fields remain in the config to preserve source
    defaults and intentionally do not affect orders. Positions exit only when
    the short moving average crosses to the opposite side of the medium one.
    """

    def __init__(self, config: CciEmaScalpingStrategyConfig) -> None:
        super().__init__(config)
        if not (
            int(config.short_ma_period)
            < int(config.medium_ma_period)
            < int(config.long_ma_period)
        ):
            raise ValueError("Moving-average periods must be strictly increasing")
        if min(
            config.take_profit_ticks,
            config.stop_loss_ticks,
            config.trailing_stop_ticks,
            config.trailing_offset_ticks,
        ) < 0:
            raise ValueError("Risk-management source values must be non-negative")
        self.instrument: Instrument | None = None
        self._deferred_entry: OrderSide | None = None
        self._build_indicators()

    def _build_indicators(self) -> None:
        exponential = bool(self.config.exponential)
        self._short_ma = _MovingAverage(int(self.config.short_ma_period), exponential)
        self._medium_ma = _MovingAverage(int(self.config.medium_ma_period), exponential)
        self._long_ma = _MovingAverage(int(self.config.long_ma_period), exponential)
        self._cci = _CommodityChannelIndex(int(self.config.cci_period))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        state = self._advance(bar)
        if state is None:
            return
        entry_side, exit_long, exit_short = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and exit_long:
            self._deferred_entry = OrderSide.SELL if entry_side == OrderSide.SELL else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short and exit_short:
            self._deferred_entry = OrderSide.BUY if entry_side == OrderSide.BUY else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and not is_short and entry_side is not None and not self._has_active_orders():
            self._submit_entry(entry_side)

    def _advance(self, bar: Bar) -> tuple[OrderSide | None, bool, bool] | None:
        close = bar.close.as_double()
        self._short_ma.update(close)
        self._medium_ma.update(close)
        self._long_ma.update(close)
        self._cci.update(close)
        if not (
            self._short_ma.initialized
            and self._medium_ma.initialized
            and self._long_ma.initialized
            and self._cci.initialized
        ):
            return None
        assert self._short_ma.value is not None
        assert self._medium_ma.value is not None
        assert self._long_ma.value is not None
        assert self._cci.value is not None
        return _signal_state(
            self._short_ma.value,
            self._medium_ma.value,
            self._long_ma.value,
            self._cci.value,
        )

    def _has_active_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide) -> None:
        assert self.instrument is not None
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side = self._deferred_entry
        self._deferred_entry = None
        self._submit_entry(side)

    def _managed_quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="cci-ema-scalping-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-ema-scalping-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._build_indicators()
        self._deferred_entry = None

        return True
