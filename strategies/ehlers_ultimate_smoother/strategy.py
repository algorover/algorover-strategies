"""Ehlers Ultimate Smoother slope strategy with EMA trend and ATR risk control."""

from __future__ import annotations

import math
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ehlers-ultimate-smoother-trend"

def ultimate_smoother_coefficients(period: int) -> tuple[float, float, float]:
    """Return the three recurrence coefficients for a valid smoother period."""
    if period < 4:
        raise ValueError("smoothing period must be at least 4")
    angle = math.sqrt(2.0) * math.pi / period
    a1 = math.exp(-angle)
    c2 = 2.0 * a1 * math.cos(angle)
    c3 = -(a1 * a1)
    c1 = (1.0 + c2 - c3) / 4.0
    return c1, c2, c3


def smoother_direction(previous_slope: float, slope: float, close: float, ema: float) -> str | None:
    """Return a direction when the smoother slope turns in the EMA regime."""
    if previous_slope <= 0.0 < slope and close > ema:
        return "LONG"
    if previous_slope >= 0.0 > slope and close < ema:
        return "SHORT"
    return None


class EhlersUltimateSmootherConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smoothing_period: PositiveInt = 20
    ema_period: PositiveInt = 200
    atr_period: PositiveInt = 14
    atr_stop_multiple: PositiveFloat = 2.0
    max_hold_bars: PositiveInt = 120
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96


class EhlersUltimateSmoother(Strategy):
    """Trade Ultimate Smoother slope turns in the EMA200 trend regime.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries happen only when flat with no pending orders. The
    source ATR stop, opposite-signal close and maximum hold exits close reduce-only and
    latch (cancel open orders, keep closing) until actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, exit latch, and an
    immediate close for a net position without a strategy stop level.
    """

    def __init__(self, config: EhlersUltimateSmootherConfig) -> None:
        if min(config.smoothing_period, config.ema_period, config.atr_period) < 4:
            raise ValueError("all indicator periods must be at least 4")
        if config.atr_stop_multiple < 0.1:
            raise ValueError("atr_stop_multiple must be at least 0.1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        super().__init__(config)
        self._c1, self._c2, self._c3 = ultimate_smoother_coefficients(config.smoothing_period)
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self._prices: list[float] = []
        self._smooth: list[float] = []
        self.previous_slope: float | None = None
        self.stop_price = 0.0
        self.hold_bars = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: object) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        ready = (
            self.previous_slope is not None
            and len(self._smooth) >= 3
            and self.ema.initialized
            and self.atr.initialized
        )
        prior = self.previous_slope
        slope = self._update(bar)
        self.previous_slope = slope
        long = self.portfolio.is_net_long(self.config.instrument_id)
        short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(long or short):
                return
            long = short = False
        if (long or short) and not self._has_protection():
            # Restart without a strategy stop level or position record: fail-safe latch
            # close before any warm-up or pending gate; no entry on that path.
            self.stop_price = 0.0
            self.hold_bars = 0
            self._latch_exit(True)
            return
        if not ready or self._pending():
            return
        close = bar.close.as_double()
        direction = smoother_direction(prior, slope, close, self.ema.value)
        if long or short:
            self.hold_bars += 1
            # A net position without a strategy stop level (e.g. after a restart) is closed.
            stop_hit = self.stop_price <= 0.0 or (
                long and bar.low.as_double() <= self.stop_price
            ) or (
                short and bar.high.as_double() >= self.stop_price
            )
            reverse = (long and direction == "SHORT") or (short and direction == "LONG")
            if stop_hit or reverse or self.hold_bars >= self.config.max_hold_bars:
                self.stop_price = 0.0
                self.hold_bars = 0
                self._latch_exit(True)
            return
        if direction == "LONG":
            self._enter(OrderSide.BUY, close)
        elif direction == "SHORT":
            self._enter(OrderSide.SELL, close)

    def _has_protection(self) -> bool:
        """True when the stop level and a strategy position record both exist."""
        return self.stop_price > 0.0 and bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._pending():
            return True
        self._exit_pending = False
        return False

    def _update(self, bar: Bar) -> float:
        close = bar.close.as_double()
        self._prices.append(close)
        if len(self._prices) > 2:
            self._prices.pop(0)
        previous = self._smooth[-1] if self._smooth else close
        second = self._smooth[-2] if len(self._smooth) > 1 else previous
        prior_price = self._prices[-2] if len(self._prices) > 1 else close
        smooth = self._c1 * (close + prior_price) / 2.0 + self._c2 * previous + self._c3 * second
        self._smooth.append(smooth)
        if len(self._smooth) > self.config.reflex_period + 1:
            self._smooth.pop(0)
        reflex = 0.0
        if len(self._smooth) > self.config.reflex_period:
            baseline = self._smooth[-self.config.reflex_period - 1]
            slope = (smooth - baseline) / self.config.reflex_period
            total = 0.0
            for count in range(1, self.config.reflex_period + 1):
                actual = self._smooth[-count - 1]
                projected = baseline + slope * (self.config.reflex_period - count)
                total += actual - projected
            total /= self.config.reflex_period
            self._mean_square = 0.04 * total * total + 0.96 * self._mean_square
            if self._mean_square > 0.0:
                reflex = total / math.sqrt(self._mean_square)
        self.ema.update_raw(close)
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        return reflex

    def _update(self, bar: Bar) -> float:
        close = bar.close.as_double()
        self._prices.append(close)
        if len(self._prices) > 3:
            self._prices.pop(0)
        if len(self._prices) < 3 or len(self._smooth) < 2:
            smooth = close
        else:
            smooth = (
                (1.0 - self._c1) * self._prices[-1]
                + (2.0 * self._c1 - self._c2) * self._prices[-2]
                - (self._c1 + self._c3) * self._prices[-3]
                + self._c2 * self._smooth[-1]
                + self._c3 * self._smooth[-2]
            )
        prior = self._smooth[-1] if self._smooth else smooth
        self._smooth.append(smooth)
        if len(self._smooth) > 3:
            self._smooth.pop(0)
        self.ema.update_raw(close)
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        return smooth - prior

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        quantity = self._quantity(close)
        if quantity is None:
            return
        self.stop_price = (
            close - self.atr.value * self.config.atr_stop_multiple
            if side == OrderSide.BUY
            else close + self.atr.value * self.config.atr_stop_multiple
        )
        self.hold_bars = 0
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        """Clear indicator, stop and trade state so a reset strategy cannot reuse a stale stop."""
        self.ema.reset()
        self.atr.reset()
        self._prices.clear()
        self._smooth.clear()
        self.previous_slope = None
        self.stop_price = 0.0
        self.hold_bars = 0
        self._exit_pending = False
