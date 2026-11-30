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


SignalSide = Literal[-1, 0, 1]


class WilderRma:
    """Pine-compatible running moving average seeded by a simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceRsi:
    """Reproduce the source RSI based on separate Wilder gain and loss averages."""

    def __init__(self, period: int) -> None:
        self._gains = WilderRma(period)
        self._losses = WilderRma(period)
        self._previous_close: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._previous_close is not None:
            change = close - self._previous_close
            gain = self._gains.update(max(change, 0.0))
            loss = self._losses.update(max(-change, 0.0))
            if gain is not None and loss is not None:
                if loss == 0.0:
                    self.value = 100.0
                elif gain == 0.0:
                    self.value = 0.0
                else:
                    self.value = 100.0 - 100.0 / (1.0 + gain / loss)
        self._previous_close = close

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._previous_close = None
        self.value = None


class SourceAdx:
    """Reproduce the source's separate DI-length and ADX-smoothing calculation."""

    def __init__(self, di_length: int, smoothing: int) -> None:
        self._tr = WilderRma(di_length)
        self._plus_dm = WilderRma(di_length)
        self._minus_dm = WilderRma(di_length)
        self._adx = WilderRma(smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            self._tr.update(high - low)
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            truerange = self._tr.update(true_range)
            up = high - self._previous_high  # type: ignore[operator]
            down = self._previous_low - low  # type: ignore[operator]
            plus_rma = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
            minus_rma = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
            if truerange and plus_rma is not None and minus_rma is not None:
                plus = 100.0 * plus_rma / truerange
                minus = 100.0 * minus_rma / truerange
                total = plus + minus
                dx = 100.0 * abs(plus - minus) / (total if total else 1.0)
                self.value = self._adx.update(dx)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.value = None


class SourceBollingerBands:
    """Calculate the source simple mean and population-standard-deviation bands."""

    def __init__(self, period: int, multiplier: float) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.period = period
        self.multiplier = multiplier
        self._values: deque[float] = deque(maxlen=period)
        self.middle: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return self.middle is not None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self.period:
            return
        mean = sum(self._values) / self.period
        deviation = sqrt(sum((value - mean) ** 2 for value in self._values) / self.period)
        width = self.multiplier * deviation
        self.middle = mean
        self.upper = mean + width
        self.lower = mean - width

    def reset(self) -> None:
        self._values.clear()
        self.middle = None
        self.upper = None
        self.lower = None


def crossed_above(previous: float, current: float, level: float) -> bool:
    """Return whether the two observations match Pine's crossover semantics."""
    return current > level and previous <= level


def crossed_below(previous: float, current: float, level: float) -> bool:
    """Return whether the two observations match Pine's crossunder semantics."""
    return current < level and previous >= level


def source_signal(
    *,
    previous_rsi: float,
    rsi: float,
    adx: float,
    low: float,
    high: float,
    lower_band: float,
    upper_band: float,
    oversold: float,
    overbought: float,
    adx_entry_level: float,
) -> SignalSide:
    """Return -1, 0, or 1 using the source entry conditions and ordering."""
    if (
        crossed_above(previous_rsi, rsi, oversold)
        and adx > adx_entry_level
        and low < lower_band
    ):
        return 1
    if (
        crossed_below(previous_rsi, rsi, overbought)
        and adx > adx_entry_level
        and high > upper_band
    ):
        return -1
    return 0


class AdxRsiMomentumIndicatorsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 435001."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    threshold: int = 20
    rsi_period: PositiveInt = 7
    oversold: float = 30.0
    overbought: float = 70.0
    bb_period: PositiveInt = 50
    bb_multiplier: PositiveFloat = 2.0
    adx_entry_level: PositiveFloat = 32.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1


class AdxRsiMomentumIndicatorsStrategy(Strategy):
    """One-hour ADX-RSI-Bollinger strategy with source limit-order behavior."""

    def __init__(self, config: AdxRsiMomentumIndicatorsStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.rsi = SourceRsi(config.rsi_period)
        self.adx = SourceAdx(config.di_length, config.adx_smoothing)
        self.bands = SourceBollingerBands(config.bb_period, config.bb_multiplier)
        self._previous_rsi: float | None = None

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
        old_rsi = self.rsi.value
        self.rsi.update(close)
        self.adx.update(high, low, close)
        self.bands.update(close)

        if old_rsi is not None:
            self._previous_rsi = old_rsi
        if (
            not allow_orders
            or self._previous_rsi is None
            or not self.rsi.initialized
            or not self.adx.initialized
            or not self.bands.initialized
        ):
            return

        # Source entry IDs are refreshed or canceled on every completed bar.
        self.cancel_all_orders(self.config.instrument_id)
        assert self.rsi.value is not None
        assert self.adx.value is not None
        assert self.bands.lower is not None
        assert self.bands.upper is not None
        target = source_signal(
            previous_rsi=self._previous_rsi,
            rsi=self.rsi.value,
            adx=self.adx.value,
            low=low,
            high=high,
            lower_band=self.bands.lower,
            upper_band=self.bands.upper,
            oversold=self.config.oversold,
            overbought=self.config.overbought,
            adx_entry_level=self.config.adx_entry_level,
        )
        current_side = self._current_side()
        if target == 0 or target == current_side:
            return
        limit_price = self.bands.upper if target == 1 else self.bands.lower
        self._submit_entry(target, current_side, limit_price)

    def _current_side(self) -> SignalSide:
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

    def _submit_entry(
        self,
        target: SignalSide,
        current_side: SignalSide,
        limit_price: float,
    ) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, limit_price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=limit_price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if current_side != 0 and current_side != target else 1.0)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=limit_price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
            instrument_price = self.instrument.make_price(limit_price)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx_rsi_momentum_indicators_strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_rsi_momentum_indicators_strategy", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        order = self.order_factory.limit(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity, price=instrument_price)
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.adx.reset()
        self.bands.reset()
        self._previous_rsi = None
