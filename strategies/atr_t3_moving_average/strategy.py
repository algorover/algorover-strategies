from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineEma:
    """Track a Pine-compatible EMA seeded by its first source value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Return the next EMA value, preserving missing upstream values."""
        if value is None:
            return None
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class T3State:
    """Track the six-stage EMA cascade used by the source T3 formula."""

    def __init__(self, period: int, volume_factor: float) -> None:
        self.volume_factor = volume_factor
        self._emas = [PineEma(period) for _ in range(6)]

    def update(self, close: float) -> float | None:
        """Return T3 after all six EMA stages are initialized."""
        values: list[float | None] = []
        current: float | None = close
        for ema in self._emas:
            current = ema.update(current)
            values.append(current)
        if current is None:
            return None

        third = values[2]
        fourth = values[3]
        fifth = values[4]
        sixth = values[5]
        assert third is not None and fourth is not None
        assert fifth is not None and sixth is not None
        factor = self.volume_factor
        c1 = -(factor**3)
        c2 = 3.0 * factor**2 + 3.0 * factor**3
        c3 = -6.0 * factor**2 - 3.0 * factor - 3.0 * factor**3
        c4 = 1.0 + 3.0 * factor + factor**3 + 3.0 * factor**2
        return c1 * sixth + c2 * fifth + c3 * fourth + c4 * third

    def reset(self) -> None:
        for ema in self._emas:
            ema.reset()


class WilderAtr:
    """Track Pine ATR using true range and Wilder's RMA recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return ATR, using high-low as true range on the first bar."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        self.value = ((self.period - 1.0) * self.value + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._seed.clear()


class AtrTrendState:
    """Track one recursive ATR trend line from the Pine source."""

    def __init__(self, factor: int, period: int) -> None:
        self.factor = factor
        self.atr = WilderAtr(period)
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the active upper or lower trend line for the current bar."""
        atr = self.atr.update(high, low, close)
        if atr is None:
            self._previous_close = close
            return None

        midpoint = (high + low) / 2.0
        upper_candidate = midpoint - self.factor * atr
        lower_candidate = midpoint + self.factor * atr
        previous_up = self.trend_up
        previous_down = self.trend_down

        if (
            self._previous_close is not None
            and previous_up is not None
            and self._previous_close > previous_up
        ):
            self.trend_up = max(upper_candidate, previous_up)
        else:
            self.trend_up = upper_candidate
        if (
            self._previous_close is not None
            and previous_down is not None
            and self._previous_close < previous_down
        ):
            self.trend_down = min(lower_candidate, previous_down)
        else:
            self.trend_down = lower_candidate

        if previous_down is not None and close > previous_down:
            self.trend = 1
        elif previous_up is not None and close < previous_up:
            self.trend = -1
        self._previous_close = close
        return self.trend_up if self.trend == 1 else self.trend_down

    def reset(self) -> None:
        self.atr.reset()
        self.trend_up = None
        self.trend_down = None
        self.trend = 1
        self._previous_close = None


@dataclass(frozen=True)
class SignalState:
    """Represent entry and channel-exit conditions for one completed bar."""

    long_entry: bool
    short_entry: bool
    long_exit: bool
    short_exit: bool


def evaluate_signals(
    *,
    close: float,
    midpoint: float,
    t3: float,
    primary_trend_line: float,
    fast_trend_line: float,
    channel_fraction: float,
) -> SignalState:
    """Return source-faithful strict entry and T3 channel-exit conditions."""
    return SignalState(
        long_entry=(
            close > primary_trend_line and close > fast_trend_line and close > t3
        ),
        short_entry=(
            close < primary_trend_line and close < fast_trend_line and close < t3
        ),
        long_exit=midpoint < t3 * (1.0 - channel_fraction),
        short_exit=midpoint > t3 * (1.0 + channel_fraction),
    )


class AtrT3MovingAverageConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the FMZ ATR and T3 moving-average strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    enable_shorts: bool = False
    channel_percent: PositiveFloat = 5.0
    t3_period: PositiveInt = 25
    t3_volume_factor: PositiveFloat = 0.72
    primary_atr_factor: PositiveInt = 5
    primary_atr_period: PositiveInt = 5
    fast_atr_factor: PositiveInt = 1
    fast_atr_period: PositiveInt = 1
    warmup_days: PositiveInt = 2


class AtrT3MovingAverage(Strategy):
    """Trade when close agrees with two ATR lines and the T3 average.

    The source uses persistent entries with pyramiding disabled. This port
    therefore avoids adding to an existing position, reverses only when the
    opposite entry condition appears, and applies the source T3 channel exits.
    """

    def __init__(self, config: AtrT3MovingAverageConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.t3 = T3State(config.t3_period, float(config.t3_volume_factor))
        self.primary_trend = AtrTrendState(
            config.primary_atr_factor,
            config.primary_atr_period,
        )
        self.fast_trend = AtrTrendState(
            config.fast_atr_factor,
            config.fast_atr_period,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update(bar)
        if signal is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and signal.long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short and signal.short_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signal.long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif self.config.enable_shorts and signal.short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update(self, bar: Bar) -> SignalState | None:
        """Update all recurrences and return conditions once every input is ready."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        t3 = self.t3.update(close)
        primary_line = self.primary_trend.update(high, low, close)
        fast_line = self.fast_trend.update(high, low, close)
        if t3 is None or primary_line is None or fast_line is None:
            return None
        return evaluate_signals(
            close=close,
            midpoint=(high + low) / 2.0,
            t3=t3,
            primary_trend_line=primary_line,
            fast_trend_line=fast_line,
            channel_fraction=float(self.config.channel_percent) / 100.0,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.t3.reset()
        self.primary_trend.reset()
        self.fast_trend.reset()
