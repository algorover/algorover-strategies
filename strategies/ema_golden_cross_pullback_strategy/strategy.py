from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-golden-cross-pullback-strategy"

def crossed_above(previous_close: float, previous_level: float, close: float, level: float) -> bool:
    """Return whether close crossed strictly above a changing level."""
    return previous_close <= previous_level and close > level


def crossed_below(previous_close: float, previous_level: float, close: float, level: float) -> bool:
    """Return whether close crossed strictly below a changing level."""
    return previous_close >= previous_level and close < level


def position_fraction(risk: float, risk_limit_high: float) -> float:
    """Return the FMZ equity fraction used for a valid positive risk distance."""
    if risk <= 0.0:
        return 0.0
    return 1.0 if risk < risk_limit_high else risk_limit_high / risk


def exit_levels(entry_price: float, risk: float, target_stop_ratio: float, *, is_long: bool) -> tuple[float, float]:
    """Return ``(stop_price, target_price)`` for the fixed entry risk."""
    if is_long:
        return (
            entry_price * (1.0 - risk),
            entry_price * (1.0 + target_stop_ratio * risk),
        )
    return (
        entry_price * (1.0 + risk),
        entry_price * (1.0 - target_stop_ratio * risk),
    )


class EmaGoldenCrossPullbackStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the FMZ EMA pullback strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    target_stop_ratio: PositiveFloat = 2.06
    risk_limit_low: PositiveFloat = 0.008
    risk_limit_high: PositiveFloat = 0.02
    pullback_ema_period: PositiveInt = 33
    pullback_limit_ema_period: PositiveInt = 165
    trend_ema_period: PositiveInt = 365
    start_day: PositiveInt = 1
    start_month: PositiveInt = 1
    start_year: PositiveInt = 2018
    warmup_days: PositiveInt = 16
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaGoldenCrossPullbackStrategy(Strategy):
    """Trade EMA recrosses after a bounded pullback in the prevailing trend.

    Pullback extrema persist between opposing EMA crosses, as Pine series variables
    do. Entry risk is frozen on the signal bar and reused for fixed stop and target
    levels after the market entry fills.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the source equity fraction (1.0, reduced to
    ``risk_limit_high / risk`` above the risk cap) becomes ``order_fraction`` times a
    bounded ``strategy_size_multiplier`` in (0, 1]. The swing stop and target are derived
    from the actual average entry price and the frozen entry risk. After a restart the
    entry risk is unknown, so the position is closed rather than held unprotected. A stop,
    target or recovery exit cancels open orders and latches reduce-only closing until
    flat with nothing pending; no entry happens on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart close and exit latch.
    """

    def __init__(self, config: EmaGoldenCrossPullbackStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self._start_ns = int(
            datetime(
                config.start_year,
                config.start_month,
                config.start_day,
                tzinfo=timezone.utc,
            ).timestamp()
            * 1_000_000_000,
        )
        self.instrument: Instrument | None = None
        self.pullback_ema = ExponentialMovingAverage(config.pullback_ema_period)
        self.pullback_limit_ema = ExponentialMovingAverage(config.pullback_limit_ema_period)
        self.trend_ema = ExponentialMovingAverage(config.trend_ema_period)
        self._previous_close: float | None = None
        self._previous_pullback_ema: float | None = None
        self._above_max_close: float | None = None
        self._above_max_high: float | None = None
        self._below_min_close: float | None = None
        self._below_min_low: float | None = None
        self._entry_risk: float | None = None
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if self.config.risk_limit_low < 0.001:
            raise ValueError("risk_limit_low must be at least 0.001")
        if self.config.risk_limit_high >= 1.0:
            raise ValueError("risk_limit_high must be below 1")
        if self.config.risk_limit_low >= self.config.risk_limit_high:
            raise ValueError("risk_limit_low must be less than risk_limit_high")
        required = self.config.bar_type.spec.timedelta * self.config.trend_ema_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days provides {available}, but at least {required} is required")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_trading=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_trading=True)

    def _process_bar(self, bar: Bar, *, allow_trading: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous_close = self._previous_close
        previous_level = self._previous_pullback_ema

        self.pullback_ema.update_raw(close)
        self.pullback_limit_ema.update_raw(close)
        self.trend_ema.update_raw(close)
        level = self.pullback_ema.value
        ready = (
            previous_close is not None
            and previous_level is not None
            and self.pullback_ema.initialized
            and self.pullback_limit_ema.initialized
            and self.trend_ema.initialized
        )
        cross_up = ready and crossed_above(previous_close, previous_level, close, level)
        cross_down = ready and crossed_below(previous_close, previous_level, close, level)
        self._update_pullback_extrema(close, high, low, cross_up=cross_up, cross_down=cross_down)
        self._previous_close = close
        self._previous_pullback_ema = level

        if not allow_trading:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position and not self._has_pending_orders()
            and self._exit_touched(high, low, is_long=is_long)
        ):
            if self._latch_exit(in_position):
                return
            in_position = False
        if not ready or bar.ts_event < self._start_ns:
            return
        if self._has_pending_orders() or in_position:
            return
        self._entry_risk = None

        if (
            cross_up
            and self._below_min_close is not None
            and self._below_min_low is not None
            and self._below_min_close < self.pullback_limit_ema.value
            and level > self.trend_ema.value
        ):
            risk = (close - self._below_min_low) / close
            if risk > self.config.risk_limit_low:
                self._enter(OrderSide.BUY, close, risk)
        elif (
            cross_down
            and self._above_max_close is not None
            and self._above_max_high is not None
            and self._above_max_close > self.pullback_limit_ema.value
            and level < self.trend_ema.value
        ):
            risk = (self._above_max_high - close) / close
            if risk > self.config.risk_limit_low:
                self._enter(OrderSide.SELL, close, risk)

    def _update_pullback_extrema(
        self,
        close: float,
        high: float,
        low: float,
        *,
        cross_up: bool,
        cross_down: bool,
    ) -> None:
        """Update persistent Pine-style extrema on and between EMA crosses."""
        if cross_up:
            self._above_max_close = close
            self._above_max_high = high
        elif self._above_max_close is not None and self._above_max_high is not None:
            self._above_max_close = max(self._above_max_close, close)
            self._above_max_high = max(self._above_max_high, high)

        if cross_down:
            self._below_min_close = close
            self._below_min_low = low
        elif self._below_min_close is not None and self._below_min_low is not None:
            self._below_min_close = min(self._below_min_close, close)
            self._below_min_low = min(self._below_min_low, low)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, risk: float) -> None:
        quantity = self._position_quantity(
            price, position_fraction(risk, self.config.risk_limit_high),
        )
        if quantity is None:
            return
        self._entry_risk = risk
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float, size_multiplier: float = 1.0):
        """Size one opening through the Runtime snapshot and the shared decision.

        ``size_multiplier`` is the source risk-cap fraction bounded to (0, 1].
        """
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
                strategy_size_multiplier=size_multiplier,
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _exit_touched(self, high: float, low: float, *, is_long: bool) -> bool:
        """Return True when the swing stop/target is touched or protection is unknown."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self._entry_risk is None:
            # Restart or net position without a strategy record: the swing risk is unknown,
            # so exit rather than hold unprotected.
            return True
        entry_price = float(positions[0].avg_px_open)
        if entry_price <= 0.0:
            return True
        stop, target = exit_levels(
            entry_price,
            self._entry_risk,
            self.config.target_stop_ratio,
            is_long=is_long,
        )
        return low <= stop or high >= target if is_long else high >= stop or low <= target

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        self._entry_risk = None
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.pullback_ema.reset()
        self.pullback_limit_ema.reset()
        self.trend_ema.reset()
        self._previous_close = None
        self._previous_pullback_ema = None
        self._above_max_close = None
        self._above_max_high = None
        self._below_min_close = None
        self._below_min_low = None
        self._entry_risk = None
        self._exit_pending = False
