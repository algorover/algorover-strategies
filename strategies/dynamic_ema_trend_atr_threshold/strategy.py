from __future__ import annotations

from datetime import timedelta
from math import isfinite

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "dynamic-ema-trend-atr-threshold"


def trend_zone(
    *,
    ema_fast: float,
    ema_slow: float,
    atr: float,
    adx: float,
    adx_threshold: float,
    atr_mult_strong: float,
    atr_mult_weak: float,
) -> int:
    """Return 1 for bull, -1 for bear, and 0 for the neutral zone."""
    multiplier = atr_mult_strong if adx > adx_threshold else atr_mult_weak
    threshold = multiplier * atr
    difference = ema_fast - ema_slow
    if difference > threshold:
        return 1
    if difference < -threshold:
        return -1
    return 0


class _Ema:
    """Track the Pine-style recursive EMA seeded by the first value."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _Rma:
    """Track Wilder's RMA with an SMA seed over valid observations."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.alpha = 1.0 / length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None or not isfinite(value):
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class DynamicEmaTrendAtrThresholdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dynamic EMA and ATR threshold strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 30
    ema_slow_length: PositiveInt = 60
    atr_length: PositiveInt = 60
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    atr_mult_strong: PositiveFloat = 0.3
    atr_mult_weak: PositiveFloat = 0.1
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0092


class DynamicEmaTrendAtrThreshold(Strategy):
    """Enter long in the bull zone and close it in the bear zone.

    The implementation mirrors the source EMA, ATR, and custom ADX recurrences.
    Neutral bars leave the current position unchanged. The source defines no
    short entry, stop-loss, or take-profit order.

    Managed runtime contract: one long netting position. Openings are sized by
    the shared capital-fraction decision (``order_fraction`` defaults to the
    legacy one-unit notional) against the Runtime exposure snapshot. A
    migration-added percent stop from the actual average fill
    (``stop_loss_pct``, checked on completed bars) cancels orders and latches
    reduce-only closes until actually flat.
    """

    def __init__(self, config: DynamicEmaTrendAtrThresholdConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in (0, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = _Ema(config.ema_fast_length)
        self._ema_slow = _Ema(config.ema_slow_length)
        self._atr = _Rma(config.atr_length)
        self._trur = _Rma(config.adx_length)
        self._plus_dm = _Rma(config.adx_length)
        self._minus_dm = _Rma(config.adx_length)
        self._adx = _Rma(config.adx_length)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None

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
        zone = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(is_long)
            return
        if zone == 0 or self._has_pending():
            return
        if zone > 0 and not is_long:
            self._enter_long(bar.close.as_double())
        elif zone < 0 and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(self, bar: Bar) -> int:
        """Update all source recurrences and return the current zone."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ema_fast = self._ema_fast.update(close)
        ema_slow = self._ema_slow.update(close)

        if self._previous_close is None:
            true_range = high - low
            plus_dm = 0.0
            minus_dm = 0.0
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            up = high - self._previous_high  # type: ignore[operator]
            down = self._previous_low - low  # type: ignore[operator]
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

        atr = self._atr.update(true_range)
        trur = self._trur.update(true_range)
        smoothed_plus = self._plus_dm.update(plus_dm)
        smoothed_minus = self._minus_dm.update(minus_dm)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

        dx: float | None = None
        if trur and smoothed_plus is not None and smoothed_minus is not None:
            plus_di = 100.0 * smoothed_plus / trur
            minus_di = 100.0 * smoothed_minus / trur
            denominator = plus_di + minus_di
            if denominator != 0.0:
                dx = 100.0 * abs(plus_di - minus_di) / denominator
        adx = self._adx.update(dx)
        if atr is None or adx is None:
            return 0
        return trend_zone(
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            atr=atr,
            adx=adx,
            adx_threshold=float(self.config.adx_threshold),
            atr_mult_strong=float(self.config.atr_mult_strong),
            atr_mult_weak=float(self.config.atr_mult_weak),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or self._open_positions():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._atr.reset()
        self._trur.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._exit_pending = False
