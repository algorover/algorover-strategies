from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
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


def stochastic_raw(
    close: float,
    period: int,
    window_highs: deque[float],
    window_lows: deque[float],
) -> float | None:
    """Return the raw Pine-style stochastic value, or None before warm-up."""
    if len(window_highs) < period or len(window_lows) < period:
        return None
    highest = max(window_highs)
    lowest = min(window_lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def signal_flags(
    *,
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    macd: float,
    macd_signal: float,
    rsi: float,
    close: float,
    vwap: float,
    stochastic_k: float,
    stochastic_d: float,
) -> tuple[bool, bool]:
    """Return the source long and short conjunctions in that order."""
    cross_up = previous_fast <= previous_slow and fast > slow
    cross_down = previous_fast >= previous_slow and fast < slow
    long_signal = (
        cross_up
        and macd > macd_signal
        and rsi > 50.0
        and close > vwap
        and stochastic_k > stochastic_d
    )
    short_signal = (
        cross_down
        and macd < macd_signal
        and rsi < 50.0
        and close < vwap
        and stochastic_k < stochastic_d
    )
    return long_signal, short_signal


def bracket_prices(entry: float, stop_loss_ratio: float, take_profit_ratio: float, *, is_long: bool) -> tuple[float, float]:
    """Return stop and take-profit prices in source strategy order."""
    if is_long:
        return entry * (1.0 - stop_loss_ratio), entry * (1.0 + take_profit_ratio)
    return entry * (1.0 + stop_loss_ratio), entry * (1.0 - take_profit_ratio)


class Advanced15MinuteChartTradingSignalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_ratio: PositiveFloat = 0.01
    take_profit_ratio: PositiveFloat = 0.02
    bb_period: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    fast_ma_period: PositiveInt = 10
    slow_ma_period: PositiveInt = 30
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    rsi_period: PositiveInt = 14
    stochastic_k_period: PositiveInt = 14
    stochastic_d_period: PositiveInt = 3
    stochastic_smooth_k: PositiveInt = 3
    vwap_period: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 1


class Advanced15MinuteChartTradingSignalStrategy(Strategy):
    """Trade MA crosses confirmed by MACD, RSI, VWAP, and Stochastic."""

    def __init__(self, config: Advanced15MinuteChartTradingSignalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_period))
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_period))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_period))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._highs: deque[float] = deque(maxlen=int(config.stochastic_k_period))
        self._lows: deque[float] = deque(maxlen=int(config.stochastic_k_period))
        self._raw_k_values: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._vwap_numerator = SimpleMovingAverage(int(config.vwap_period))
        self._vwap_denominator = SimpleMovingAverage(int(config.vwap_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._macd_value = 0.0
        self._macd_signal_value = 0.0
        self._stochastic_k = 0.0
        self._stochastic_d = 0.0
        self._vwap = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # Brackets begin affecting bars after the signal-bar close entry.
        if is_long and (low <= self._stop_price or high >= self._take_profit_price):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_brackets()
            is_long = False
        elif is_short and (high >= self._stop_price or low <= self._take_profit_price):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_brackets()
            is_short = False

        long_signal, short_signal = self._advance(bar)
        if self._has_pending_orders():
            return

        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_price, self._take_profit_price = bracket_prices(
                close,
                float(self.config.stop_loss_ratio),
                float(self.config.take_profit_ratio),
                is_long=True,
            )
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_price, self._take_profit_price = bracket_prices(
                close,
                float(self.config.stop_loss_ratio),
                float(self.config.take_profit_ratio),
                is_long=False,
            )

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        typical_price = (high + low + close) / 3.0

        previous_fast = float(self._fast_ma.value) if self._fast_ma.initialized else self._previous_fast
        previous_slow = float(self._slow_ma.value) if self._slow_ma.initialized else self._previous_slow
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            self._macd_value = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(self._macd_value)
            if self._macd_signal.initialized:
                self._macd_signal_value = float(self._macd_signal.value)
        self._rsi.update_raw(close)

        self._highs.append(high)
        self._lows.append(low)
        raw_k = stochastic_raw(close, int(self.config.stochastic_k_period), self._highs, self._lows)
        if raw_k is not None:
            self._stochastic_k = raw_k
            self._raw_k_values.append(raw_k)
            self._stochastic_d = sum(self._raw_k_values) / len(self._raw_k_values)

        self._vwap_numerator.update_raw(typical_price * volume)
        self._vwap_denominator.update_raw(volume)
        if (
            self._vwap_numerator.initialized
            and self._vwap_denominator.initialized
            and float(self._vwap_denominator.value) != 0.0
        ):
            self._vwap = float(self._vwap_numerator.value) / float(self._vwap_denominator.value)

        long_signal = False
        short_signal = False
        if (
            self._fast_ma.initialized
            and self._slow_ma.initialized
            and self._macd_signal.initialized
            and self._rsi.initialized
            and self._vwap_numerator.initialized
            and previous_fast is not None
            and previous_slow is not None
        ):
            long_signal, short_signal = signal_flags(
                previous_fast=previous_fast,
                previous_slow=previous_slow,
                fast=float(self._fast_ma.value),
                slow=float(self._slow_ma.value),
                macd=self._macd_value,
                macd_signal=self._macd_signal_value,
                rsi=float(self._rsi.value),
                close=close,
                vwap=self._vwap,
                stochastic_k=self._stochastic_k,
                stochastic_d=self._stochastic_d,
            )

        self._previous_fast = float(self._fast_ma.value) if self._fast_ma.initialized else self._previous_fast
        self._previous_slow = float(self._slow_ma.value) if self._slow_ma.initialized else self._previous_slow
        return long_signal, short_signal

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
            emit_order_sizing_rejection(strategy_slug="advanced-15-minute-chart-trading-signal", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="advanced-15-minute-chart-trading-signal",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        return quantity

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._raw_k_values.clear()
        self._previous_fast = None
        self._previous_slow = None
        self._reset_brackets()
