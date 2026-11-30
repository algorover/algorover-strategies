from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isqrt
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def weighted_moving_average(values: Sequence[float], length: int) -> float | None:
    """Return the latest linearly weighted average when enough values exist."""
    if length <= 0:
        raise ValueError("length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2
    return sum((index + 1) * value for index, value in enumerate(window)) / denominator


def hull_moving_average(values: Sequence[float], length: int) -> float | None:
    """Calculate the Pine-compatible HMA from a close-price sequence."""
    if length <= 0:
        raise ValueError("length must be positive")
    half_length = max(1, length // 2)
    root_length = max(1, isqrt(length))
    required = length + root_length - 1
    if len(values) < required:
        return None

    transformed: list[float] = []
    start = len(values) - root_length
    for end_index in range(start, len(values)):
        prefix = values[: end_index + 1]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        assert half is not None and full is not None
        transformed.append(2.0 * half - full)
    return weighted_moving_average(transformed, root_length)


def qualify_signal(
    *,
    close: float,
    baseline: float,
    atr: float,
    hma: float,
    qualifier_multiplier: float,
    pbcq_enabled: bool,
    pbcq_low: float | None,
) -> tuple[bool, bool]:
    """Return the source long and short conditions for one completed bar."""
    qualifier = qualifier_multiplier * atr
    is_long = close > baseline and close - baseline >= qualifier and close > hma
    is_short = close < baseline and baseline - close >= qualifier and close < hma
    pbcq_valid = not pbcq_enabled or (pbcq_low is not None and pbcq_low > baseline)
    return is_long and pbcq_valid, is_short and pbcq_valid


class BaselineCrossQualifierAtrHmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    baseline_length: PositiveInt = 20
    pbcq_enabled: bool = True
    pbcq_bars_ago: PositiveInt = 3
    atr_length: PositiveInt = 14
    volatility_multiplier: PositiveFloat = 2.0
    range_multiplier: PositiveFloat = 1.0
    qualifier_multiplier: PositiveFloat = 0.5
    take_profit_type: str = "1 Take Profit"
    hma_length: PositiveInt = 50
    warmup_days: PositiveInt = 56


class BaselineCrossQualifierAtrHma(Strategy):
    """Baseline qualifier strategy with ATR ranges and HMA trend bias.

    The unused volatility multiplier is retained because it is an exposed input
    in the source. The source signal logic does not reference it. PBCQ compares
    the historical low with the current baseline for both trade directions.
    """

    def __init__(self, config: BaselineCrossQualifierAtrHmaConfig) -> None:
        super().__init__(config)
        if config.take_profit_type != "1 Take Profit":
            raise ValueError("Only the complete source default exit is supported")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._baseline = SimpleMovingAverage(int(config.baseline_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._closes: deque[float] = deque(maxlen=int(config.hma_length) * 2)
        self._lows: deque[float] = deque(maxlen=int(config.pbcq_bars_ago) + 1)
        self._range_high: float | None = None
        self._range_low: float | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._exit_hit(long=is_long, short=is_short, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            is_short = False

        long_signal, short_signal = self._advance(bar)
        if self._has_pending() or (not long_signal and not short_signal):
            return

        close = bar.close.as_double()
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        self._baseline.update_raw(close)
        self._atr.handle_bar(bar)
        self._closes.append(close)
        self._lows.append(low)

        if not self._baseline.initialized or not self._atr.initialized:
            return False, False
        hma = hull_moving_average(list(self._closes), int(self.config.hma_length))
        if hma is None:
            return False, False

        baseline = float(self._baseline.value)
        atr = float(self._atr.value)
        offset = float(self.config.range_multiplier) * atr
        self._range_high = baseline + offset
        self._range_low = baseline - offset
        bars_ago = int(self.config.pbcq_bars_ago)
        pbcq_low = self._lows[-(bars_ago + 1)] if len(self._lows) > bars_ago else None
        return qualify_signal(
            close=close,
            baseline=baseline,
            atr=atr,
            hma=hma,
            qualifier_multiplier=float(self.config.qualifier_multiplier),
            pbcq_enabled=bool(self.config.pbcq_enabled),
            pbcq_low=pbcq_low,
        )

    def _exit_hit(self, *, long: bool, short: bool, high: float, low: float) -> bool:
        if self._range_high is None or self._range_low is None:
            return False
        if long:
            return high >= self._range_high or low <= self._range_low
        if short:
            return low <= self._range_low or high >= self._range_high
        return False

    def _has_pending(self) -> bool:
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
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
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
                strategy_slug="baseline-cross-qualifier-atr-hma",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="baseline-cross-qualifier-atr-hma",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._baseline.reset()
        self._atr.reset()
        self._closes.clear()
        self._lows.clear()
        self._range_high = None
        self._range_low = None
