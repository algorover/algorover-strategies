from __future__ import annotations

import math
from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-macd-reloaded-7669"

MA_TYPES = frozenset(
    {"SMA", "EMA", "WMA", "DEMA", "TMA", "VAR", "WWMA", "ZLEMA", "TSF", "HULL", "TILL"}
)

SignalSide = Literal["LONG", "SHORT"]


def histogram_cross(previous_histogram: float, histogram: float) -> SignalSide | None:
    if previous_histogram <= 0.0 and histogram > 0.0:
        return "LONG"
    if previous_histogram >= 0.0 and histogram < 0.0:
        return "SHORT"
    return None


def _sma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def _wma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def _linreg(values: list[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    if length == 1:
        return window[-1]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denominator = sum((index - x_mean) ** 2 for index in range(length))
    slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(window)) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


class _EmaState:
    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, source: float) -> float | None:
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * source + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class MacdReloadedMa:
    """Pine ``getMA`` for one length and selected moving-average type."""

    def __init__(self, ma_type: str, length: int, *, tillson_volume_factor: float = 0.7) -> None:
        if ma_type not in MA_TYPES:
            raise ValueError(f"Unsupported MA type: {ma_type}")
        if length < 1:
            raise ValueError("MA length must be positive")
        self.ma_type = ma_type
        self.length = length
        self.tillson_volume_factor = tillson_volume_factor
        capacity = length * 4 + int(math.sqrt(length)) + 32
        self.sources: list[float] = []
        self._sources_max = capacity
        self.changes_up: deque[float] = deque(maxlen=9)
        self.changes_down: deque[float] = deque(maxlen=9)
        self.var_value = 0.0
        self.wwma_value = 0.0
        self._ema = _EmaState(length)
        self._dema1 = _EmaState(length)
        self._dema2 = _EmaState(length)
        self._zlema_sources: deque[float] = deque(maxlen=length + 4)
        self._zlema_ema = _EmaState(length)
        self._hull_diffs: deque[float] = deque(maxlen=max(1, round(math.sqrt(length))) + 2)
        self._t3_emas = [_EmaState(length) for _ in range(6)]
        factor = tillson_volume_factor
        b3 = factor * factor * factor
        self._t3_coeffs = (
            -b3,
            3.0 * factor * factor + 3.0 * b3,
            -6.0 * factor * factor - 3.0 * factor - 3.0 * b3,
            1.0 + 3.0 * factor + b3 + 3.0 * factor * factor,
        )
        self._previous_input: float | None = None

    def _append(self, source: float) -> None:
        self.sources.append(source)
        if len(self.sources) > self._sources_max:
            self.sources = self.sources[-self._sources_max :]

    def update(self, source: float) -> float | None:
        previous = self.sources[-1] if self.sources else source
        self._append(source)
        self.changes_up.append(max(source - previous, 0.0))
        self.changes_down.append(max(previous - source, 0.0))
        alpha = 2.0 / (self.length + 1.0)
        denominator = sum(self.changes_up) + sum(self.changes_down)
        cmo = 0.0 if denominator == 0.0 else (sum(self.changes_up) - sum(self.changes_down)) / denominator
        weight = alpha * abs(cmo)
        self.var_value = weight * source + (1.0 - weight) * self.var_value
        ww_alpha = 1.0 / self.length
        self.wwma_value = ww_alpha * source + (1.0 - ww_alpha) * self.wwma_value

        ema_value = self._ema.update(source)
        ema1 = self._dema1.update(source)
        dema_value = None
        if ema1 is not None:
            ema2 = self._dema2.update(ema1)
            if ema2 is not None:
                dema_value = 2.0 * ema1 - ema2

        lag = self.length // 2 if self.length % 2 == 0 else (self.length - 1) // 2
        self._zlema_sources.append(source)
        zlema_value = None
        if len(self._zlema_sources) > lag:
            adjusted = source + source - self._zlema_sources[-lag - 1]
            zlema_value = self._zlema_ema.update(adjusted)

        tma_value = self._tma()
        tsf_value = self._tsf()
        hull_value = self._hull()
        till_value = self._till(source)

        if self.ma_type == "VAR":
            return self.var_value
        if self.ma_type == "WWMA":
            return self.wwma_value
        if self.ma_type == "SMA":
            return _sma(self.sources, self.length)
        if self.ma_type == "EMA":
            return ema_value
        if self.ma_type == "WMA":
            return _wma(self.sources, self.length)
        if self.ma_type == "DEMA":
            return dema_value
        if self.ma_type == "TMA":
            return tma_value
        if self.ma_type == "ZLEMA":
            return zlema_value
        if self.ma_type == "TSF":
            return tsf_value
        if self.ma_type == "HULL":
            return hull_value
        return till_value

    def _tma(self) -> float | None:
        first_length = math.ceil(self.length / 2)
        second_length = math.floor(self.length / 2) + 1
        first_values = [
            value
            for end in range(first_length, len(self.sources) + 1)
            if (value := _sma(self.sources[:end], first_length)) is not None
        ]
        return _sma(first_values, second_length)

    def _tsf(self) -> float | None:
        current = _linreg(self.sources, self.length, 0)
        prior = _linreg(self.sources, self.length, 1)
        if current is None or prior is None:
            return None
        return current + current - prior

    def _hull(self) -> float | None:
        half_length = max(1, int(self.length / 2))
        outer_length = max(1, round(math.sqrt(self.length)))
        half = _wma(self.sources, half_length)
        full = _wma(self.sources, self.length)
        if half is None or full is None:
            return None
        self._hull_diffs.append(2.0 * half - full)
        return _wma(list(self._hull_diffs), outer_length)

    def _till(self, source: float) -> float | None:
        stage = source
        stages: list[float] = []
        for ema in self._t3_emas:
            value = ema.update(stage)
            if value is None:
                return None
            stages.append(value)
            stage = value
        c1, c2, c3, c4 = self._t3_coeffs
        return c1 * stages[5] + c2 * stages[4] + c3 * stages[3] + c4 * stages[2]

    def reset(self) -> None:
        self.sources.clear()
        self.changes_up.clear()
        self.changes_down.clear()
        self.var_value = 0.0
        self.wwma_value = 0.0
        for state in (self._ema, self._dema1, self._dema2, self._zlema_ema, *self._t3_emas):
            state.reset()
        self._zlema_sources.clear()
        self._hull_diffs.clear()
        self._previous_input = None


class MacdReloadedSignal:
    """MACD line and trigger from three ``getMA`` calls on the selected MA type."""

    def __init__(
        self,
        *,
        ma_type: str,
        fast_length: int,
        slow_length: int,
        signal_length: int,
        tillson_volume_factor: float,
    ) -> None:
        self.fast = MacdReloadedMa(ma_type, fast_length, tillson_volume_factor=tillson_volume_factor)
        self.slow = MacdReloadedMa(ma_type, slow_length, tillson_volume_factor=tillson_volume_factor)
        self.signal = MacdReloadedMa(ma_type, signal_length, tillson_volume_factor=tillson_volume_factor)
        self.histogram = 0.0
        self.previous_histogram: float | None = None

    @property
    def initialized(self) -> bool:
        return self.previous_histogram is not None

    def update(self, source: float) -> SignalSide | None:
        fast_value = self.fast.update(source)
        slow_value = self.slow.update(source)
        if fast_value is None or slow_value is None:
            return None
        macd_line = fast_value - slow_value
        trigger = self.signal.update(macd_line)
        if trigger is None:
            return None
        next_histogram = macd_line - trigger
        if self.previous_histogram is None:
            self.previous_histogram = next_histogram
            self.histogram = next_histogram
            return None
        cross = histogram_cross(self.previous_histogram, next_histogram)
        self.previous_histogram = self.histogram
        self.histogram = next_histogram
        return cross

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.histogram = 0.0
        self.previous_histogram = None


class TvMacdReloaded7669Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    source: str = "close"
    ma_type: str = "VAR"
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    tillson_volume_factor: PositiveFloat = 0.7
    stop_loss_pct: PositiveFloat = 50.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TvMacdReloaded7669(Strategy):
    """Histogram zero-cross flip with selectable MACD moving-average families.

    Preserves Pine defaults: close source, VAR type, lengths 12/26/9, and Tillson
    volume factor 0.7. Long on ``crossover(hist, 0)`` and short on
    ``crossunder(hist, 0)``; opposite signals close reduce-only first and defer the
    new entry until flat. Managed capital-fraction sizing replaces implicit default
    sizing; an added percentage stop from the actual average fill protects net positions.
    """

    def __init__(self, config: TvMacdReloaded7669Config) -> None:
        super().__init__(config)
        if config.ma_type not in MA_TYPES:
            raise ValueError(f"Unsupported ma_type: {config.ma_type}")
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.indicator = MacdReloadedSignal(
            ma_type=config.ma_type,
            fast_length=int(config.fast_length),
            slow_length=int(config.slow_length),
            signal_length=int(config.signal_length),
            tillson_volume_factor=float(config.tillson_volume_factor),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._advance(bar, trade=True)
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            in_position = False
        if signal is None or self._has_pending():
            return
        side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _source_price(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        values = {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        try:
            return values[self.config.source]
        except KeyError as exc:
            raise ValueError(f"Unsupported source: {self.config.source}") from exc

    def _advance(self, bar: Bar, *, trade: bool) -> SignalSide | None:
        source = self._source_price(bar)
        if not trade:
            self.indicator.update(source)
            return None
        return self.indicator.update(source)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _qty(self, price: float):
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self._exit_pending = False
        self._deferred_entry = None
