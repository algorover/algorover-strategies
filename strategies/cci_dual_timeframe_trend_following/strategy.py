from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Signal:
    enter_long: bool = False
    enter_short: bool = False
    close_long: bool = False
    close_short: bool = False


class _Ema:
    """Pine v3 EMA with an SMA seed after a complete input window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class _WaveTrend:
    """Calculate the source WaveTrend value used by position exits."""

    def __init__(self, length: int) -> None:
        self._esa = _Ema(length)
        self._deviation = _Ema(length)
        self._index = _Ema(length * 2 + 1)

    def update(self, close: float) -> float | None:
        esa = self._esa.update(close)
        if esa is None:
            return None
        deviation = self._deviation.update(abs(close - esa))
        if deviation is None or deviation == 0.0:
            return None
        channel_index = (close - esa) / (0.015 * deviation)
        return self._index.update(channel_index)


class _CciDualSignals:
    """Reproduce the source CCI entries and indicator-driven exits."""

    def __init__(
        self,
        short_length: int,
        long_length: int,
        falling_length: int,
        wt_length: int,
        turn_length: int,
        standard_length: int,
    ) -> None:
        self._short_closes: deque[float] = deque(maxlen=short_length)
        self._long_closes: deque[float] = deque(maxlen=long_length)
        self._falling_values: deque[float] = deque(maxlen=falling_length)
        self._wave_trend = _WaveTrend(wt_length)
        self._turn_values: deque[float] = deque(maxlen=turn_length)
        self._standard_values: deque[float] = deque(maxlen=standard_length)
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._previous_count: int | None = None

    @staticmethod
    def _cci(values: deque[float]) -> float | None:
        if len(values) < values.maxlen:
            return None
        mean = sum(values) / len(values)
        mean_deviation = sum(abs(value - mean) for value in values) / len(values)
        return (values[-1] - mean) / (0.015 * mean_deviation) if mean_deviation else 0.0

    @staticmethod
    def _midrange(values: deque[float]) -> float | None:
        if len(values) < values.maxlen:
            return None
        return (min(values) + max(values)) / 2.0

    def update(self, close: float, *, long_losing: bool, short_losing: bool) -> _Signal:
        self._short_closes.append(close)
        self._long_closes.append(close)
        short_cci = self._cci(self._short_closes)
        long_cci = self._cci(self._long_closes)

        wave_trend = self._wave_trend.update(close)
        count: int | None = None
        if wave_trend is not None:
            self._turn_values.append(wave_trend)
            self._standard_values.append(wave_trend)
            turn = self._midrange(self._turn_values)
            standard = self._midrange(self._standard_values)
            if turn is not None and standard is not None:
                count = int(wave_trend > turn) + int(wave_trend > standard)

        signal = _Signal()
        if short_cci is not None and long_cci is not None:
            previous_short = self._previous_short
            previous_long = self._previous_long
            previous_falling = list(self._falling_values)
            crossed_up = (
                previous_short is not None
                and previous_long is not None
                and short_cci > long_cci
                and previous_short <= previous_long
            )
            crossed_down = (
                previous_short is not None
                and previous_long is not None
                and short_cci < long_cci
                and previous_short >= previous_long
            )
            long_change = long_cci - previous_long if previous_long is not None else 0.0
            short_change = short_cci - previous_short if previous_short is not None else 0.0
            falling = (
                len(previous_falling) == self._falling_values.maxlen
                and all(short_cci < value for value in previous_falling)
            )
            crossed_below_minus_100 = (
                previous_short is not None and short_cci < -100.0 <= previous_short
            )
            crossed_above_100 = (
                previous_long is not None and long_cci > 100.0 >= previous_long
            )
            count_change = (
                count - self._previous_count
                if count is not None and self._previous_count is not None
                else 0
            )
            signal = _Signal(
                enter_long=crossed_up and long_change > 0.0,
                enter_short=crossed_down and long_change < 0.0 and falling,
                close_long=(long_cci < 0.0 and short_cci < -50.0 and short_change < 0.0)
                or (crossed_below_minus_100 and long_losing and count_change < 0),
                close_short=(long_cci > 0.0 and short_cci > 100.0 and short_change > 0.0)
                or (crossed_above_100 and short_losing and count_change > 0),
            )
        if short_cci is not None:
            self._previous_short = short_cci
            self._falling_values.append(short_cci)
        if long_cci is not None:
            self._previous_long = long_cci
        if count is not None:
            self._previous_count = count
        return signal


class CciDualTimeframeTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    short_length: PositiveInt = 14
    long_length: PositiveInt = 56
    falling_length: PositiveInt = 2
    wt_length: PositiveInt = 10
    turn_length: PositiveInt = 9
    standard_length: PositiveInt = 26
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4


class CciDualTimeframeTrendFollowing(Strategy):
    """FMZ 433076 dual-CCI trend follower on one-hour closing prices."""

    def __init__(self, config: CciDualTimeframeTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _CciDualSignals(
            int(config.short_length),
            int(config.long_length),
            int(config.falling_length),
            int(config.wt_length),
            int(config.turn_length),
            int(config.standard_length),
        )
        self._entry_price: float | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> _Signal:
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id) if trade else False
        is_short = self.portfolio.is_net_short(self.config.instrument_id) if trade else False
        signal = self._signals.update(
            close,
            long_losing=is_long and self._entry_price is not None and close < self._entry_price,
            short_losing=is_short and self._entry_price is not None and close > self._entry_price,
        )
        if not trade or self._has_pending():
            return signal

        if signal.close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            self._entry_price = None
        if signal.close_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            self._entry_price = None
        if signal.enter_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif signal.enter_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._entry_price = price

    def _quantity(self, price: float):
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
                strategy_slug="cci-dual-timeframe-trend-following", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-dual-timeframe-trend-following", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

        return True
