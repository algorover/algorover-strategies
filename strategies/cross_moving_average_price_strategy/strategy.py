from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timezone
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SUPPORTED_MA_TYPES = frozenset({"SMA", "EMA", "VWMA", "DEMA", "TEMA", "KAMA", "PCMA"})
SUPPORTED_SOURCES = frozenset({"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"})


def next_trend(previous: int, close: float, high: float, low: float, ma: float, anti_saw: bool) -> int:
    """Return the persistent Pine trend state after one completed bar."""
    if not anti_saw:
        if close > ma:
            return 1
        if close < ma:
            return -1
        return previous
    if low > ma:
        return 1
    if high < ma:
        return -1
    return previous


def reversal_direction(previous: int, current: int) -> int:
    """Return 1 or -1 only for a complete reversal from the opposite state."""
    if previous == -1 and current == 1:
        return 1
    if previous == 1 and current == -1:
        return -1
    return 0


class _EmaState:
    """Maintain the recursive EMA form needed by the source variants."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return None
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class _MovingAverageState:
    """Compute all FMZ moving-average choices and apply the source offset."""

    def __init__(self, period: int, ma_type: str, offset: int) -> None:
        self.period = period
        self.ma_type = ma_type
        self.offset = offset
        self.sources: deque[float] = deque(maxlen=period + 1)
        self.noise_changes: deque[float] = deque(maxlen=period)
        self.weighted: deque[tuple[float, float]] = deque(maxlen=period)
        self.outputs: deque[float | None] = deque(maxlen=offset + 1)
        self.ema = _EmaState(period)
        self.dema_source = _EmaState(period)
        self.dema_close_first = _EmaState(period)
        self.dema_close_second = _EmaState(period)
        self.tema_first = _EmaState(period)
        self.tema_second = _EmaState(period)
        self.tema_third = _EmaState(period)
        self.kama_value = 0.0

    def update(self, source: float, close: float, volume: float) -> float | None:
        previous_source = self.sources[-1] if self.sources else source
        self.noise_changes.append(abs(source - previous_source))
        self.sources.append(source)
        self.weighted.append((source, volume))
        value = self._calculate(source, close, previous_source)
        self.outputs.append(value)
        if len(self.outputs) <= self.offset:
            return None
        return self.outputs[0]

    def _calculate(self, source: float, close: float, previous_source: float) -> float | None:
        if self.ma_type == "EMA":
            return self.ema.update(source)
        if self.ma_type == "DEMA":
            first = self.dema_source.update(source)
            nested = self.dema_close_second.update(self.dema_close_first.update(close))
            if first is None or nested is None:
                return None
            return 2.0 * first - nested
        if self.ma_type == "TEMA":
            first = self.tema_first.update(source)
            second = self.tema_second.update(first)
            third = self.tema_third.update(second)
            if first is None or second is None or third is None:
                return None
            return 3.0 * first - 3.0 * second + third
        if self.ma_type == "KAMA":
            if len(self.sources) <= self.period:
                return None
            signal = abs(source - self.sources[0])
            noise = sum(self.noise_changes)
            ratio = signal / noise if noise else 0.0
            smoothing = (ratio * (0.20 - 0.05) + 0.05) ** 2
            self.kama_value += smoothing * (source - self.kama_value)
            return self.kama_value
        if len(self.sources) < self.period:
            return None
        window = list(self.sources)[-self.period :]
        if self.ma_type == "SMA":
            return sum(window) / self.period
        if self.ma_type == "VWMA":
            total_volume = sum(item[1] for item in self.weighted)
            return sum(item[0] * item[1] for item in self.weighted) / total_volume if total_volume else 0.0
        return (max(window) + min(window)) / 2.0

    def reset(self) -> None:
        self.sources.clear()
        self.noise_changes.clear()
        self.weighted.clear()
        self.outputs.clear()
        for state in (
            self.ema,
            self.dema_source,
            self.dema_close_first,
            self.dema_close_second,
            self.tema_first,
            self.tema_second,
            self.tema_third,
        ):
            state.reset()
        self.kama_value = 0.0


class CrossMovingAveragePriceStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    enable_long: bool = True
    enable_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.3
    max_hold_bars: PositiveInt = 30
    ma_type: str = "SMA"
    ma_source: str = "close"
    ma_length: int = 30
    ma_offset: int = 0
    anti_saw: bool = True
    from_year: int = 1900
    to_year: int = 2100
    from_month: int = 1
    to_month: int = 12
    from_day: int = 1
    to_day: int = 31
    warmup_days: int = 30


class CrossMovingAveragePriceStrategy(Strategy):
    """Trade FMZ 433441 price-versus-average reversals on completed daily bars."""

    def __init__(self, config: CrossMovingAveragePriceStrategyConfig) -> None:
        self._validate_config(config)
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.average = _MovingAverageState(config.ma_length, config.ma_type, config.ma_offset)
        self.trend = 0
        self._held_bars = 0

    @staticmethod
    def _validate_config(config: CrossMovingAveragePriceStrategyConfig) -> None:
        if config.ma_type not in SUPPORTED_MA_TYPES:
            raise ValueError(f"Unsupported moving average type: {config.ma_type}")
        if config.ma_source not in SUPPORTED_SOURCES:
            raise ValueError(f"Unsupported moving average source: {config.ma_source}")
        if config.ma_length < 1 or config.ma_offset < 0:
            raise ValueError("Moving average length must be positive and offset must be non-negative")
        if config.order_fraction <= 0.0:
            raise ValueError("order_fraction must be positive")
        if config.warmup_days < config.ma_length + config.ma_offset:
            raise ValueError("Warm-up days must cover the moving average length and offset")
        datetime(config.from_year, config.from_month, config.from_day, tzinfo=timezone.utc)
        datetime(config.to_year, config.to_month, config.to_day, 23, 59, tzinfo=timezone.utc)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, allow_orders: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        source = self._source_value(bar)
        ma = self.average.update(source, close, bar.volume.as_double())
        if allow_orders and self._holding_limit_reached():
            if ma is not None:
                self.trend = next_trend(self.trend, close, high, low, ma, self.config.anti_saw)
            return
        if ma is None:
            return
        previous = self.trend
        self.trend = next_trend(previous, close, high, low, ma, self.config.anti_saw)
        if not allow_orders:
            return
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        start, end = self._trading_window()
        if timestamp > end:
            self._close_position()
            return
        direction = reversal_direction(previous, self.trend)
        if timestamp <= start or timestamp >= end:
            return
        if direction == 1 and self.config.enable_long:
            self._enter_or_reverse(OrderSide.BUY, close)
        elif direction == -1 and self.config.enable_short:
            self._enter_or_reverse(OrderSide.SELL, close)
        elif self.portfolio.is_net_long(self.config.instrument_id) and not self.config.enable_short and self.trend == -1:
            self._close_position()
        elif self.portfolio.is_net_short(self.config.instrument_id) and not self.config.enable_long and self.trend == 1:
            self._close_position()

    def _source_value(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self.config.ma_source == "open":
            return open_price
        if self.config.ma_source == "high":
            return high
        if self.config.ma_source == "low":
            return low
        if self.config.ma_source == "hl2":
            return (high + low) / 2.0
        if self.config.ma_source == "hlc3":
            return (high + low + close) / 3.0
        if self.config.ma_source == "hlcc4":
            return (high + low + 2.0 * close) / 4.0
        if self.config.ma_source == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return close

    def _trading_window(self) -> tuple[datetime, datetime]:
        start = datetime(
            self.config.from_year,
            self.config.from_month,
            self.config.from_day,
            tzinfo=timezone.utc,
        )
        end = datetime(
            self.config.to_year,
            self.config.to_month,
            self.config.to_day,
            23,
            59,
            tzinfo=timezone.utc,
        )
        return start, end

    def _enter_or_reverse(self, side: OrderSide, close: float) -> None:
        is_aligned = (
            side == OrderSide.BUY and self.portfolio.is_net_long(self.config.instrument_id)
        ) or (
            side == OrderSide.SELL and self.portfolio.is_net_short(self.config.instrument_id)
        )
        if is_aligned:
            return
        if (self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)):
            return
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        quantity = self._entry_quantity(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _entry_quantity(self, price: float):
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
                strategy_slug="cross-moving-average-price-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cross-moving-average-price-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.average.reset()
        self.trend = 0
        self._held_bars = 0
