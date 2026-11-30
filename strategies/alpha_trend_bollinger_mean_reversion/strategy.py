from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal[-1, 0, 1]


class SimpleAtr:
    """Calculate Pine's simple moving average of true range."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._ranges: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._ranges.append(true_range)
        self._previous_close = close
        self.value = sum(self._ranges) / self.period if len(self._ranges) == self.period else None

    def reset(self) -> None:
        self.value = None
        self._ranges.clear()
        self._previous_close = None


class MoneyFlowIndex:
    """Calculate Pine-style MFI from typical price and volume."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._positive: deque[float] = deque(maxlen=period)
        self._negative: deque[float] = deque(maxlen=period)
        self._previous_typical: float | None = None

    def update(self, typical_price: float, volume: float) -> None:
        raw_flow = typical_price * volume
        positive = raw_flow if self._previous_typical is not None and typical_price > self._previous_typical else 0.0
        negative = raw_flow if self._previous_typical is not None and typical_price < self._previous_typical else 0.0
        self._positive.append(positive)
        self._negative.append(negative)
        self._previous_typical = typical_price
        if len(self._positive) < self.period:
            self.value = None
            return
        positive_sum = sum(self._positive)
        negative_sum = sum(self._negative)
        if negative_sum == 0.0:
            self.value = 100.0 if positive_sum > 0.0 else 50.0
            return
        self.value = 100.0 - 100.0 / (1.0 + positive_sum / negative_sum)

    def reset(self) -> None:
        self.value = None
        self._positive.clear()
        self._negative.clear()
        self._previous_typical = None


class RelativeStrengthIndex:
    """Calculate Pine's Wilder-smoothed RSI for the no-volume option."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, source: float) -> None:
        if self._previous is None:
            self._previous = source
            return
        change = source - self._previous
        self._previous = source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            self._average_gain = (self._average_gain * (self.period - 1) + gain) / self.period
            self._average_loss = (self._average_loss * (self.period - 1) + loss) / self.period
        self.value = self._to_rsi(self._average_gain, self._average_loss)

    @staticmethod
    def _to_rsi(average_gain: float, average_loss: float) -> float:
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    def reset(self) -> None:
        self.value = None
        self._previous = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


class BollingerBands:
    """Calculate a population-deviation Bollinger envelope from closes."""

    def __init__(self, period: int, multiplier: float) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.period = period
        self.multiplier = multiplier
        self.upper: float | None = None
        self.lower: float | None = None
        self._values: deque[float] = deque(maxlen=period)

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self.period:
            self.upper = None
            self.lower = None
            return
        mean = sum(self._values) / self.period
        deviation = sqrt(sum((value - mean) ** 2 for value in self._values) / self.period)
        self.upper = mean + self.multiplier * deviation
        self.lower = mean - self.multiplier * deviation

    def reset(self) -> None:
        self.upper = None
        self.lower = None
        self._values.clear()


def alpha_trend_value(*, previous: float, bullish: bool, up_trend: float, down_trend: float) -> float:
    """Return the recursive AlphaTrend value for one confirmed bar."""
    return max(up_trend, previous) if bullish else min(down_trend, previous)


def entry_signal(
    *,
    previous_close: float,
    close: float,
    previous_upper: float,
    upper: float,
    previous_lower: float,
    lower: float,
    alpha_two_bars_ago: float,
    previous_alpha: float,
    alpha: float,
) -> PositionSide:
    """Return 1 for the dual long crossover, -1 for the dual short crossunder, or 0."""
    price_crossed_upper = close > upper and previous_close <= previous_upper
    alpha_crossed_up = alpha > previous_alpha and previous_alpha <= alpha_two_bars_ago
    if price_crossed_upper and alpha_crossed_up:
        return 1
    price_crossed_lower = close < lower and previous_close >= previous_lower
    alpha_crossed_down = alpha < previous_alpha and previous_alpha >= alpha_two_bars_ago
    if price_crossed_lower and alpha_crossed_down:
        return -1
    return 0


class AlphaTrendBollingerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 446435."""

    instrument_id: InstrumentId
    bar_type: BarType
    multiplier: PositiveFloat = 1.0
    common_period: PositiveInt = 14
    no_volume_data: bool = False
    bb_period: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    exit_enabled: bool = True
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1


class AlphaTrendBollingerStrategy(Strategy):
    """Trade the source dual-cross signals and reverse opposing net positions."""

    def __init__(self, config: AlphaTrendBollingerConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.atr = SimpleAtr(20)
        self.mfi = MoneyFlowIndex(config.common_period)
        self.rsi = RelativeStrengthIndex(config.common_period)
        self.bands = BollingerBands(config.bb_period, config.bb_multiplier)
        self._alpha_history: deque[float] = deque(maxlen=2)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None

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
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        typical_price = (high + low + close) / 3.0
        self.atr.update(high, low, close)
        self.mfi.update(typical_price, bar.volume.as_double())
        self.rsi.update(close)
        self.bands.update(close)

        momentum = self.rsi.value if self.config.no_volume_data else self.mfi.value
        if self.atr.value is not None and momentum is not None:
            previous_alpha = self._alpha_history[-1] if self._alpha_history else 0.0
            alpha = alpha_trend_value(
                previous=previous_alpha,
                bullish=momentum >= 50.0,
                up_trend=low - self.atr.value * self.config.multiplier,
                down_trend=high + self.atr.value * self.config.multiplier,
            )
            signal: PositionSide = 0
            if (
                len(self._alpha_history) == 2
                and self._previous_close is not None
                and self._previous_upper is not None
                and self._previous_lower is not None
                and self.bands.upper is not None
                and self.bands.lower is not None
            ):
                signal = entry_signal(
                    previous_close=self._previous_close,
                    close=close,
                    previous_upper=self._previous_upper,
                    upper=self.bands.upper,
                    previous_lower=self._previous_lower,
                    lower=self.bands.lower,
                    alpha_two_bars_ago=self._alpha_history[0],
                    previous_alpha=self._alpha_history[1],
                    alpha=alpha,
                )
            self._alpha_history.append(alpha)
            if allow_orders and signal != 0 and signal != self._current_side():
                self._submit_market_target(signal, close)

        self._previous_close = close
        self._previous_upper = self.bands.upper
        self._previous_lower = self.bands.lower

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
        """Return the total open quantity owned by this strategy."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_market_target(self, target: PositionSide, price: float) -> None:
        assert self.instrument is not None
        current_side = self._current_side()
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if current_side != 0 and current_side != target else 1.0)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="alpha_trend_bollinger_mean_reversion", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="alpha_trend_bollinger_mean_reversion", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        order = self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY if target == 1 else OrderSide.SELL, quantity=quantity)
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.mfi.reset()
        self.rsi.reset()
        self.bands.reset()
        self._alpha_history.clear()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
