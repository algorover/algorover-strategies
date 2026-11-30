from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class WilderAverage:
    """Calculate a Pine-compatible running moving average after an SMA seed."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("Wilder average period must be positive")
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.values.append(value)
            if len(self.values) < self.period:
                return None
            self.value = sum(self.values) / self.period
        else:
            self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class AtrState:
    """Calculate true range and Wilder ATR from completed bars."""

    def __init__(self, period: int) -> None:
        self.average = WilderAverage(period)
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        return self.average.update(true_range)


class RsiState:
    """Calculate Pine RSI using Wilder averages of close-to-close changes."""

    def __init__(self, period: int) -> None:
        self.gains = WilderAverage(period)
        self.losses = WilderAverage(period)
        self.previous_close: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        average_gain = self.gains.update(max(change, 0.0))
        average_loss = self.losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else None
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


class SupertrendState:
    """Reproduce Pine `ta.supertrend` ATR bands and numeric direction output."""

    def __init__(self, period: int, factor: float) -> None:
        if factor <= 0.0:
            raise ValueError("Supertrend factor must be positive")
        self.factor = factor
        self.atr = AtrState(period)
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        previous_close = self.previous_close
        self.previous_close = close
        atr = self.atr.update(high, low, close)
        if atr is None:
            return None
        middle = (high + low) / 2.0
        basic_upper = middle + self.factor * atr
        basic_lower = middle - self.factor * atr
        if self.supertrend is None:
            self.upper_band = basic_upper
            self.lower_band = basic_lower
            self.supertrend = basic_upper
            self.direction = 1
            return self.direction

        assert self.upper_band is not None
        assert self.lower_band is not None
        assert previous_close is not None
        previous_upper = self.upper_band
        previous_lower = self.lower_band
        previous_supertrend = self.supertrend
        self.lower_band = (
            basic_lower
            if basic_lower > previous_lower or previous_close < previous_lower
            else previous_lower
        )
        self.upper_band = (
            basic_upper
            if basic_upper < previous_upper or previous_close > previous_upper
            else previous_upper
        )
        if previous_supertrend == previous_upper:
            self.direction = -1 if close > self.upper_band else 1
        else:
            self.direction = 1 if close < self.lower_band else -1
        self.supertrend = self.lower_band if self.direction == -1 else self.upper_band
        return self.direction


@dataclass(frozen=True)
class SignalSnapshot:
    """Return the completed-bar signal and ATR used for protective prices."""

    long: bool
    short: bool
    atr: float | None
    rsi: float | None
    direction: int | None
    volume_average: float | None


class AlphaBeastSignalState:
    """Maintain the FMZ indicator state without relying on engine indicator types."""

    def __init__(
        self,
        *,
        rsi_length: int,
        rsi_threshold: int,
        atr_length: int,
        supertrend_factor: float,
        supertrend_length: int,
        volume_sma_length: int,
        volume_multiplier: float,
    ) -> None:
        self.rsi_threshold = rsi_threshold
        self.volume_multiplier = volume_multiplier
        self.rsi = RsiState(rsi_length)
        self.atr = AtrState(atr_length)
        self.supertrend = SupertrendState(supertrend_length, supertrend_factor)
        self.volumes: deque[float] = deque(maxlen=volume_sma_length)
        self.volume_sma_length = volume_sma_length

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> SignalSnapshot:
        rsi = self.rsi.update(close)
        atr = self.atr.update(high, low, close)
        direction = self.supertrend.update(high, low, close)
        self.volumes.append(volume)
        volume_average = (
            sum(self.volumes) / self.volume_sma_length
            if len(self.volumes) == self.volume_sma_length
            else None
        )
        ready = rsi is not None and atr is not None and direction is not None and volume_average is not None
        volume_boost = ready and volume > volume_average * self.volume_multiplier
        # The source compares the numeric direction directly with close, not with zero.
        long_signal = bool(volume_boost and direction < close and rsi > self.rsi_threshold)
        short_signal = bool(
            volume_boost and direction > close and rsi < 100 - self.rsi_threshold
        )
        return SignalSnapshot(
            long=long_signal,
            short=short_signal,
            atr=atr,
            rsi=rsi,
            direction=direction,
            volume_average=volume_average,
        )


class AlphaBeastConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 489633 inputs and execution controls for daily bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveInt = 60
    atr_length: PositiveInt = 14
    atr_stop_multiplier: PositiveFloat = 1.2
    risk_reward_ratio: PositiveFloat = 2.5
    supertrend_factor: PositiveFloat = 3.0
    supertrend_length: PositiveInt = 10
    volume_sma_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.20
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class AlphaBeast(Strategy):
    """Faithful bar-based migration of the FMZ Alpha Beast strategy."""

    def __init__(self, config: AlphaBeastConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signals = AlphaBeastSignalState(
            rsi_length=config.rsi_length,
            rsi_threshold=config.rsi_threshold,
            atr_length=config.atr_length,
            supertrend_factor=config.supertrend_factor,
            supertrend_length=config.supertrend_length,
            volume_sma_length=config.volume_sma_length,
            volume_multiplier=config.volume_multiplier,
        )
        self.entry_order: Any | None = None
        self.take_profit_order: Any | None = None
        self.stop_loss_order: Any | None = None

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

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        snapshot = self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            volume=bar.volume.as_double(),
        )
        if not allow_orders or snapshot.atr is None:
            return
        if snapshot.long:
            self._apply_signal(OrderSide.BUY, close, snapshot.atr)
        elif snapshot.short:
            self._apply_signal(OrderSide.SELL, close, snapshot.atr)

    def _apply_signal(self, side: OrderSide, close: float, atr: float) -> None:
        """Enter, reverse, or refresh the source stop and limit prices."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        same_side = (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        stop_price, take_profit_price = self._protective_prices(side, close, atr)
        if same_side:
            self._refresh_protection(stop_price, take_profit_price)
            return
        if self.entry_order is not None and self.entry_order.is_open:
            return
        if is_long or is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_bracket(side, close, stop_price, take_profit_price)

    def _protective_prices(self, side: OrderSide, close: float, atr: float) -> tuple[float, float]:
        distance = atr * self.config.atr_stop_multiplier
        if side == OrderSide.BUY:
            return close - distance, close + distance * self.config.risk_reward_ratio
        return close + distance, close - distance * self.config.risk_reward_ratio

    def _order_quantity(self, close: float):
        """Return managed quantity using current equity and current exposure."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=close, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=close, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="alpha-beast", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="alpha-beast", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def _submit_bracket(
        self,
        side: OrderSide,
        close: float,
        stop_price: float,
        take_profit_price: float,
    ) -> None:
        assert self.instrument is not None
        quantity = self._order_quantity(close)
        if quantity is None:
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit_price),
            sl_trigger_price=self.instrument.make_price(stop_price),
        )
        self.entry_order, self.stop_loss_order, self.take_profit_order = order_list.orders

    def _refresh_protection(self, stop_price: float, take_profit_price: float) -> None:
        """Update active protection because Pine calls strategy.exit on every signal."""
        assert self.instrument is not None
        new_stop = self.instrument.make_price(stop_price)
        new_take_profit = self.instrument.make_price(take_profit_price)
        if (
            self.stop_loss_order is not None
            and self.stop_loss_order.is_open
            and self.stop_loss_order.trigger_price != new_stop
        ):
            self.modify_order(self.stop_loss_order, trigger_price=new_stop)
        if (
            self.take_profit_order is not None
            and self.take_profit_order.is_open
            and self.take_profit_order.price != new_take_profit
        ):
            self.modify_order(self.take_profit_order, price=new_take_profit)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signals = AlphaBeastSignalState(
            rsi_length=self.config.rsi_length,
            rsi_threshold=self.config.rsi_threshold,
            atr_length=self.config.atr_length,
            supertrend_factor=self.config.supertrend_factor,
            supertrend_length=self.config.supertrend_length,
            volume_sma_length=self.config.volume_sma_length,
            volume_multiplier=self.config.volume_multiplier,
        )
        self.entry_order = None
        self.take_profit_order = None
        self.stop_loss_order = None
