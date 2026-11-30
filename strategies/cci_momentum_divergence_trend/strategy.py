from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta
from statistics import fmean

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def pine_cci(values: tuple[float, ...]) -> float | None:
    """Return Pine-style CCI for a complete source window."""

    if not values:
        return None
    average = fmean(values)
    mean_deviation = fmean(abs(value - average) for value in values)
    if mean_deviation <= 1e-12:
        return 0.0
    return (values[-1] - average) / (0.015 * mean_deviation)


def crossed_zero(previous: float | None, current: float) -> bool:
    """Match Pine ``ta.cross(value, 0)`` in either crossing direction."""

    if previous is None:
        return False
    return (current > 0.0 and previous <= 0.0) or (current < 0.0 and previous >= 0.0)


class PineRsi:
    """Incrementally calculate RSI with Pine's Wilder RMA initialization."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Consume one close and return the current RSI, or ``None`` during warm-up."""

        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._average_gain = fmean(self._seed_gains)
            self._average_loss = fmean(self._seed_losses)
        else:
            weight = self.length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.length
            self._average_loss = (self._average_loss * weight + loss) / self.length
        if self._average_loss <= 1e-12:
            return 100.0 if self._average_gain > 1e-12 else None
        ratio = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + ratio)

    def reset(self) -> None:
        """Clear all accumulated closes and Wilder averages."""

        self._previous_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


class CciMomentumDivergenceTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ 454730 inputs and fixed order size."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    entry_signal_source: str = "CCI"
    ccimom_length: PositiveInt = 10
    use_divergence: bool = True
    rsi_overbought: PositiveInt = 65
    rsi_oversold: PositiveInt = 35
    rsi_length: PositiveInt = 14
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class CciMomentumDivergenceTrend(Strategy):
    """Trade the FMZ CCI or momentum cross with RSI and divergence gates.

    The source uses ``ta.cross`` for both named cross variables, so either zero
    crossing can satisfy either entry before the RSI gates select direction.
    It defines no stop-loss or take-profit. Opposite entries reverse the net
    position, while repeated entries in the current direction are ignored.
    """

    def __init__(self, config: CciMomentumDivergenceTrendConfig) -> None:
        super().__init__(config)
        if config.entry_signal_source not in {"CCI", "Momentum"}:
            raise ValueError("entry_signal_source must be CCI or Momentum")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be lower than rsi_overbought")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.ccimom_length + 1)
        self._rsi = PineRsi(config.rsi_length)
        self._rsi_values: deque[float] = deque(maxlen=4)
        self._previous_source: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: object) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signals = self._update_indicators(bar.close.as_double())
        if signals is None or self._has_pending():
            return
        long_signal, short_signal = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long:
            if short_signal:
                self._reverse(OrderSide.SELL)
            return
        if is_short:
            if long_signal:
                self._reverse(OrderSide.BUY)
            return
        if long_signal:
            self._enter(OrderSide.BUY)
        elif short_signal:
            self._enter(OrderSide.SELL)

    def _update_indicators(self, close: float) -> tuple[bool, bool] | None:
        """Update close-based indicators and return ``(long, short)`` signals."""

        self._closes.append(close)
        rsi = self._rsi.update(close)
        if rsi is not None:
            self._rsi_values.append(rsi)
        source = self._source_value()
        if source is None:
            return None
        crossed = crossed_zero(self._previous_source, source)
        self._previous_source = source
        if rsi is None:
            return None
        oversold = any(value <= self.config.rsi_oversold for value in self._rsi_values)
        overbought = any(value >= self.config.rsi_overbought for value in self._rsi_values)
        bullish_divergence = len(self._rsi_values) >= 3 and self._rsi_values[-1] > self._rsi_values[-2] < self._rsi_values[-3]
        bearish_divergence = len(self._rsi_values) >= 3 and self._rsi_values[-1] < self._rsi_values[-2] > self._rsi_values[-3]
        long_signal = crossed and oversold and (not self.config.use_divergence or bullish_divergence)
        short_signal = crossed and overbought and (not self.config.use_divergence or bearish_divergence)
        return long_signal, short_signal

    def _source_value(self) -> float | None:
        """Return the selected FMZ source value after its required warm-up."""

        length = self.config.ccimom_length
        if self.config.entry_signal_source == "Momentum":
            if len(self._closes) < length + 1:
                return None
            return self._closes[-1] - self._closes[0]
        if len(self._closes) < length:
            return None
        return pine_cci(tuple(self._closes)[-length:])

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self):
        assert self.instrument is not None
        return self._managed_quantity(self._last_price)

    def _enter(self, side: OrderSide) -> None:
        quantity = self._quantity()
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _reverse(self, side: OrderSide) -> None:
        """Close the current net position and submit the source-sized opposite entry."""

        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(side)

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
                strategy_slug="cci-momentum-divergence-trend", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-momentum-divergence-trend", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._rsi_values.clear()
        self._previous_source = None

        return True
