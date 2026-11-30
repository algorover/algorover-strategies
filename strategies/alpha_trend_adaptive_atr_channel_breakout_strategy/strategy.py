from __future__ import annotations

from collections import deque
from datetime import timedelta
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
SourceName = Literal["close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"]


class SimpleAtr:
    """Calculate Pine-compatible true range with simple moving average smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._ranges: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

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
    """Calculate the source Pine MFI from typical price and bar volume."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._positive: deque[float] = deque(maxlen=period)
        self._negative: deque[float] = deque(maxlen=period)
        self._previous_source: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, source: float, volume: float) -> None:
        flow = source * volume
        positive = flow if self._previous_source is not None and source > self._previous_source else 0.0
        negative = flow if self._previous_source is not None and source < self._previous_source else 0.0
        self._positive.append(positive)
        self._negative.append(negative)
        self._previous_source = source
        if len(self._positive) < self.period:
            self.value = None
            return
        positive_sum = sum(self._positive)
        negative_sum = sum(self._negative)
        if negative_sum == 0.0:
            self.value = 100.0 if positive_sum > 0.0 else 50.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + positive_sum / negative_sum)

    def reset(self) -> None:
        self.value = None
        self._positive.clear()
        self._negative.clear()
        self._previous_source = None


class WilderRsi:
    """Calculate Pine-compatible RSI for the source no-volume alternative."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._previous_source: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, source: float) -> None:
        if self._previous_source is None:
            self._previous_source = source
            return
        change = source - self._previous_source
        self._previous_source = source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = ((self.period - 1) * self._average_gain + gain) / self.period
            self._average_loss = ((self.period - 1) * self._average_loss + loss) / self.period
        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.value = None
        self._previous_source = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None


def source_price(
    *,
    source: SourceName,
    open_price: float,
    high: float,
    low: float,
    close: float,
) -> float:
    """Return the selected Pine source value for one confirmed bar."""
    if source == "close":
        return close
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "open":
        return open_price
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + 2.0 * close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    raise ValueError(f"Unsupported source: {source}")


def alpha_trend_value(*, previous: float, bullish: bool, up_trend: float, down_trend: float) -> float:
    """Return the recursive AlphaTrend channel value for the current bar."""
    return max(up_trend, previous) if bullish else min(down_trend, previous)


def alpha_trend_signal(history: list[float], current: float) -> PositionSide:
    """Return the Pine crossover direction against the value two bars earlier."""
    if len(history) < 3:
        return 0
    previous = history[-1]
    two_bars_ago = history[-2]
    three_bars_ago = history[-3]
    if current > two_bars_ago and previous <= three_bars_ago:
        return 1
    if current < two_bars_ago and previous >= three_bars_ago:
        return -1
    return 0


class AlphaTrendAdaptiveAtrChannelBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 426357."""

    instrument_id: InstrumentId
    bar_type: BarType
    multiplier: PositiveFloat = 1.0
    common_period: PositiveInt = 14
    source: SourceName = "close"
    use_rsi: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1


class AlphaTrendAdaptiveAtrChannelBreakoutStrategy(Strategy):
    """Trade confirmed AlphaTrend crossovers and reverse on opposite signals."""

    def __init__(self, config: AlphaTrendAdaptiveAtrChannelBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.atr = SimpleAtr(config.common_period)
        self.mfi = MoneyFlowIndex(config.common_period)
        self.rsi = WilderRsi(config.common_period)
        self._alpha_history: list[float] = []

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
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        selected_source = source_price(
            source=self.config.source,
            open_price=open_price,
            high=high,
            low=low,
            close=close,
        )
        typical_price = (high + low + close) / 3.0
        self.atr.update(high, low, close)
        self.mfi.update(typical_price, bar.volume.as_double())
        self.rsi.update(selected_source)

        direction_value = self.rsi.value if self.config.use_rsi else self.mfi.value
        if self.atr.value is None or direction_value is None:
            return
        previous_alpha = self._alpha_history[-1] if self._alpha_history else 0.0
        alpha = alpha_trend_value(
            previous=previous_alpha,
            bullish=direction_value >= 50.0,
            up_trend=low - self.atr.value * self.config.multiplier,
            down_trend=high + self.atr.value * self.config.multiplier,
        )
        signal = alpha_trend_signal(self._alpha_history, alpha)
        self._alpha_history.append(alpha)

        if allow_orders and signal != 0 and signal != self._current_side():
            self._submit_market_target(signal, close)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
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
            emit_order_sizing_rejection(strategy_slug="alpha_trend_adaptive_atr_channel_breakout_strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="alpha_trend_adaptive_atr_channel_breakout_strategy", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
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
        self._alpha_history.clear()
