from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BollMABollStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the representable defaults of FMZ strategy 146391."""

    instrument_id: InstrumentId
    bar_type: BarType
    band_ma_period: PositiveInt = 13
    bollinger_period: PositiveInt = 25
    close_ma_period: PositiveInt = 7
    rsi_period: PositiveInt = 12
    bollinger_deviation: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1


@dataclass(frozen=True)
class _IndicatorSnapshot:
    """Values required to evaluate one completed bar against its predecessor."""

    close: float
    upper: float
    middle: float
    lower: float
    upper_ma: float
    lower_ma: float
    close_ma: float
    rsi: float


@dataclass(frozen=True)
class _Signal:
    """Return structure for the four ordered FMZ signal conditions."""

    enter_long: bool = False
    enter_short: bool = False
    exit_long: bool = False
    exit_short: bool = False


@dataclass(frozen=True)
class _Action:
    """One market action and its logical position-unit change."""

    side: OrderSide
    unit_delta: int
    reduce_only: bool


class _BollMABollSignalState:
    """Calculate the source BBANDS, SMA, and Wilder RSI values from bar closes."""

    def __init__(
        self,
        band_ma_period: int,
        bollinger_period: int,
        close_ma_period: int,
        rsi_period: int,
        bollinger_deviation: float,
    ) -> None:
        self.band_ma_period = band_ma_period
        self.bollinger_period = bollinger_period
        self.close_ma_period = close_ma_period
        self.rsi_period = rsi_period
        self.bollinger_deviation = bollinger_deviation
        self.closes: deque[float] = deque(maxlen=max(bollinger_period, close_ma_period))
        self.upper_values: deque[float] = deque(maxlen=band_ma_period)
        self.lower_values: deque[float] = deque(maxlen=band_ma_period)
        self.previous_snapshot: _IndicatorSnapshot | None = None
        self.rsi_previous_close: float | None = None
        self.rsi_seed_gains: list[float] = []
        self.rsi_seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> _Signal:
        """Update indicators and return signals for one completed source-period bar."""
        rsi = self._update_rsi(close)
        self.closes.append(close)
        if len(self.closes) < self.bollinger_period or rsi is None:
            return _Signal()

        bollinger_closes = list(self.closes)[-self.bollinger_period :]
        middle = sum(bollinger_closes) / self.bollinger_period
        variance = sum((value - middle) ** 2 for value in bollinger_closes) / self.bollinger_period
        offset = self.bollinger_deviation * sqrt(variance)
        upper = middle + offset
        lower = middle - offset
        self.upper_values.append(upper)
        self.lower_values.append(lower)

        if len(self.upper_values) < self.band_ma_period or len(self.closes) < self.close_ma_period:
            return _Signal()

        snapshot = _IndicatorSnapshot(
            close=close,
            upper=upper,
            middle=middle,
            lower=lower,
            upper_ma=sum(self.upper_values) / self.band_ma_period,
            lower_ma=sum(self.lower_values) / self.band_ma_period,
            close_ma=sum(list(self.closes)[-self.close_ma_period :]) / self.close_ma_period,
            rsi=rsi,
        )
        signal = self.evaluate(self.previous_snapshot, snapshot)
        self.previous_snapshot = snapshot
        return signal

    @staticmethod
    def evaluate(previous: _IndicatorSnapshot | None, current: _IndicatorSnapshot) -> _Signal:
        """Apply the source's strict crossover, slope, width, and RSI comparisons."""
        if previous is None:
            return _Signal()

        enter_long = (
            current.upper > current.upper_ma
            and previous.upper < previous.upper_ma
            and current.lower < previous.lower
            and current.middle > previous.middle
            and current.close > current.close_ma
            and current.rsi > 60.0
        )
        enter_short = (
            current.lower < current.lower_ma
            and previous.lower > previous.lower_ma
            and current.upper > previous.upper
            and current.middle < previous.middle
            and current.close < current.close_ma
            and current.rsi < 40.0
        )
        width_contracting = (
            current.upper - current.lower < previous.upper - previous.lower
        )
        exit_long = (
            width_contracting
            and current.upper < current.upper_ma
            and previous.upper > previous.upper_ma
        )
        exit_short = (
            width_contracting
            and current.lower > current.lower_ma
            and previous.lower < previous.lower_ma
        )
        return _Signal(enter_long, enter_short, exit_long, exit_short)

    def _update_rsi(self, close: float) -> float | None:
        if self.rsi_previous_close is None:
            self.rsi_previous_close = close
            return None

        change = close - self.rsi_previous_close
        self.rsi_previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.rsi_seed_gains.append(gain)
            self.rsi_seed_losses.append(loss)
            if len(self.rsi_seed_gains) < self.rsi_period:
                return None
            self.average_gain = sum(self.rsi_seed_gains) / self.rsi_period
            self.average_loss = sum(self.rsi_seed_losses) / self.rsi_period
        else:
            weight = self.rsi_period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.rsi_period
            self.average_loss = (self.average_loss * weight + loss) / self.rsi_period

        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.closes.clear()
        self.upper_values.clear()
        self.lower_values.clear()
        self.previous_snapshot = None
        self.rsi_previous_close = None
        self.rsi_seed_gains.clear()
        self.rsi_seed_losses.clear()
        self.average_gain = None
        self.average_loss = None


def _actions_for_signal(signal: _Signal, position_units: int) -> tuple[_Action, ...]:
    """Return at most one bounded entry, reversal, or full-position exit."""
    if signal.exit_long and position_units > 0:
        return (_Action(OrderSide.SELL, -position_units, True),)
    if signal.exit_short and position_units < 0:
        return (_Action(OrderSide.BUY, -position_units, True),)
    if signal.enter_long and position_units <= 0:
        return (_Action(OrderSide.BUY, 1 - position_units, False),)
    if signal.enter_short and position_units >= 0:
        return (_Action(OrderSide.SELL, -1 - position_units, False),)
    return ()


class BollMABollStrategy(Strategy):
    """Trade the FMZ Bollinger-band MA crossover rules on one-minute bars."""

    def __init__(self, config: BollMABollStrategyConfig) -> None:
        super().__init__(config)
        if float(config.order_fraction) > float(config.max_total_exposure_fraction):
            raise ValueError("order_fraction must be <= max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_state = _BollMABollSignalState(
            band_ma_period=config.band_ma_period,
            bollinger_period=config.bollinger_period,
            close_ma_period=config.close_ma_period,
            rsi_period=config.rsi_period,
            bollinger_deviation=config.bollinger_deviation,
        )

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
            self.signal_state.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self.signal_state.update(bar.close.as_double())
        actions = _actions_for_signal(signal, self._position_units())
        if not actions:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        for action in actions:
            self._submit_market(action, bar.close.as_double())

    def _submit_market(self, action: _Action, price: float) -> bool:
        assert self.instrument is not None
        position = self._open_position()
        if action.reduce_only:
            quantity = position.quantity if position is not None else None
        else:
            quantity = self._entry_quantity(price)
            if quantity is not None and position is not None:
                opposite = (action.side == OrderSide.BUY and position.is_short) or (
                    action.side == OrderSide.SELL and position.is_long
                )
                if opposite:
                    quantity = self._rounded_quantity(
                        quantity.as_double() + position.quantity.as_double(),
                    )
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=action.side,
            quantity=quantity,
            reduce_only=action.reduce_only,
        )
        self.submit_order(order)
        return True

    def _entry_quantity(self, price: float):
        assert self.instrument is not None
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
            quantity = self._rounded_quantity(decision.raw_quantity)
            if quantity is None:
                return None
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bollmaboll",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bollmaboll",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _rounded_quantity(self, raw_quantity: float):
        assert self.instrument is not None
        try:
            return round_order_quantity(
                raw_quantity=raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bollmaboll",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _position_units(self) -> int:
        position = self._open_position()
        if position is None:
            return 0
        return 1 if position.is_long else -1

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
