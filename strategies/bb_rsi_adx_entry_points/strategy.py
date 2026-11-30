from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


class WilderRma:
    """Pine-compatible Wilder average seeded with a simple average."""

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


class SourceAdx:
    """Calculate Pine ADX with independent DI and smoothing periods."""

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
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
        smoothed_tr = self._tr.update(true_range)

        if self._previous_high is not None and self._previous_low is not None:
            up = high - self._previous_high
            down = self._previous_low - low
            plus_rma = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
            minus_rma = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
            if smoothed_tr and plus_rma is not None and minus_rma is not None:
                plus = 100.0 * plus_rma / smoothed_tr
                minus = 100.0 * minus_rma / smoothed_tr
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
    """Calculate Pine SMA bands and the one-deviation-percent B value."""

    def __init__(self, length: int, standard_deviations: float) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if standard_deviations <= 0.0:
            raise ValueError("standard_deviations must be positive")
        self.length = length
        self.standard_deviations = standard_deviations
        self._values: deque[float] = deque(maxlen=length)
        self.upper: float | None = None
        self.lower: float | None = None
        self.percent_b: float | None = None

    @property
    def initialized(self) -> bool:
        return self.upper is not None

    def update(self, value: float) -> None:
        self._values.append(value)
        if len(self._values) < self.length:
            return
        basis = sum(self._values) / self.length
        deviation = sqrt(sum((item - basis) ** 2 for item in self._values) / self.length)
        outer = self.standard_deviations * deviation
        inner_multiplier = self.standard_deviations - 1.0 if self.standard_deviations > 1.0 else 1.0
        inner = inner_multiplier * deviation
        self.upper = basis + outer
        self.lower = basis - outer
        denominator = 2.0 * inner
        self.percent_b = (value - (basis - inner)) / denominator if denominator else None

    def reset(self) -> None:
        self._values.clear()
        self.upper = None
        self.lower = None
        self.percent_b = None


def entry_direction(
    *,
    low: float,
    high: float,
    lower: float,
    upper: float,
    percent_b: float,
    rsi: float,
    adx: float,
    long_percent_b_min: float,
    long_rsi_min: float,
    long_rsi_max: float,
    short_percent_b_max: float,
    short_rsi_min: float,
    short_rsi_max: float,
    adx_min: float,
) -> PositionSide:
    """Return long, short, or flat using the source's strict precedence rules."""
    if (
        low < lower
        and percent_b > long_percent_b_min
        and long_rsi_min < rsi < long_rsi_max
        and adx > adx_min
    ):
        return 1
    if (
        high > upper
        and percent_b < short_percent_b_max
        and short_rsi_min < rsi < short_rsi_max
        and adx > adx_min
    ):
        return -1
    return 0


class BbRsiAdxEntryPointsConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 362403."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 9
    standard_deviations: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_min: float = 25.0
    long_percent_b_min: float = 0.0
    long_rsi_min: float = 30.0
    long_rsi_max: float = 50.0
    short_percent_b_max: float = 1.0
    short_rsi_min: float = 50.0
    short_rsi_max: float = 70.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1


class BbRsiAdxEntryPointsStrategy(Strategy):
    """Trade source reversal entries at the close of each completed bar."""

    def __init__(self, config: BbRsiAdxEntryPointsConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = SourceBollingerBands(config.bb_length, config.standard_deviations)
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self.adx = SourceAdx(config.di_length, config.adx_smoothing)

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
        self.bollinger.update(close)
        self.rsi.update_raw(close)
        self.adx.update(high, low, close)
        if not allow_orders or not self.bollinger.initialized or not self.rsi.initialized or not self.adx.initialized:
            return
        if self._real_loss_exit(close):
            return
        assert self.bollinger.lower is not None
        assert self.bollinger.upper is not None
        assert self.bollinger.percent_b is not None
        assert self.adx.value is not None
        direction = entry_direction(
            low=low,
            high=high,
            lower=self.bollinger.lower,
            upper=self.bollinger.upper,
            percent_b=self.bollinger.percent_b,
            rsi=self.rsi.value * 100.0,
            adx=self.adx.value,
            long_percent_b_min=self.config.long_percent_b_min,
            long_rsi_min=self.config.long_rsi_min,
            long_rsi_max=self.config.long_rsi_max,
            short_percent_b_max=self.config.short_percent_b_max,
            short_rsi_min=self.config.short_rsi_min,
            short_rsi_max=self.config.short_rsi_max,
            adx_min=self.config.adx_min,
        )
        self._submit_market_target(direction, close)

    def _real_loss_exit(self, close: float) -> bool:
        """Flatten a position after an adverse completed-bar move from its fill average."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
            if positions and close <= float(positions[0].avg_px_open) * (
                1.0 - float(self.config.stop_loss_pct) / 100.0
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        elif self.portfolio.is_net_short(self.config.instrument_id):
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
            if positions and close >= float(positions[0].avg_px_open) * (
                1.0 + float(self.config.stop_loss_pct) / 100.0
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        return False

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
        """Open or reverse one source position without same-side pyramiding."""
        current_side = self._current_side()
        if target == 0 or target == current_side:
            return
        assert self.instrument is not None
        quantity = self._qty(
            price=price,
            close_quantity=self._open_quantity() if current_side != 0 else 0.0,
        )
        # The caller supplies the completed-bar close as the sizing price.  Keep
        # the reversal order topology: the existing position is included in the
        # netting order only after the shared decision approves the replacement.
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, *, close_quantity: float = 0.0):
        """Size a replacement target through the shared V3 exposure contract."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            raw_quantity = decision.raw_quantity + max(float(close_quantity), 0.0)
            quantity = round_order_quantity(
                raw_quantity=raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-adx-entry-points",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-adx-entry-points",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.rsi.reset()
        self.adx.reset()
