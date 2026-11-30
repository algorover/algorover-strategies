"""Ehlers Roofing Filter signal primitives."""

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


STRATEGY_SLUG = "ehlers-roofing-filter-trend"

class RoofingFilterState:
    """Incrementally calculate Ehlers' two-stage Roofing Filter."""

    def __init__(self, hp_period: int, lp_period: int) -> None:
        if lp_period < 4 or hp_period <= lp_period:
            raise ValueError("filter periods require hp_period > lp_period >= 4")
        hp_angle = math.sqrt(2.0) * math.pi / hp_period
        self._alpha = (
            math.cos(hp_angle) + math.sin(hp_angle) - 1.0
        ) / math.cos(hp_angle)
        lp_angle = math.sqrt(2.0) * math.pi / lp_period
        a1 = math.exp(-lp_angle)
        self._c2 = 2.0 * a1 * math.cos(lp_angle)
        self._c3 = -(a1 * a1)
        self._c1 = 1.0 - self._c2 - self._c3
        self._prices: list[float] = []
        self._high_pass: list[float] = []
        self._roof: list[float] = []

    def update(self, price: float) -> float:
        """Consume one finite price and return the current filter value."""
        if not math.isfinite(price):
            raise ValueError("price must be finite")
        self._prices.append(float(price))
        if len(self._prices) < 3:
            self._high_pass.append(0.0)
            self._roof.append(0.0)
            return 0.0
        if len(self._prices) > 3:
            self._prices.pop(0)
        hp1 = self._high_pass[-1]
        hp2 = self._high_pass[-2]
        high_pass = (
            (1.0 - self._alpha / 2.0) ** 2
            * (self._prices[-1] - 2.0 * self._prices[-2] + self._prices[-3])
            + 2.0 * (1.0 - self._alpha) * hp1
            - (1.0 - self._alpha) ** 2 * hp2
        )
        roof1 = self._roof[-1]
        roof2 = self._roof[-2]
        roof = (
            self._c1 * (high_pass + hp1) / 2.0
            + self._c2 * roof1
            + self._c3 * roof2
        )
        self._high_pass.append(high_pass)
        self._roof.append(roof)
        if len(self._high_pass) > 3:
            self._high_pass.pop(0)
        if len(self._roof) > 3:
            self._roof.pop(0)
        return roof


def roofing_direction(previous: float, current: float, close: float, ema: float) -> str | None:
    """Return a zero-cross direction only inside the matching EMA regime."""
    if previous <= 0.0 < current and close > ema:
        return "LONG"
    if previous >= 0.0 > current and close < ema:
        return "SHORT"
    return None


def validate_parameters(hp_period: int, lp_period: int, order_fraction: float) -> None:
    """Validate the filter relationship and maximum notional fraction."""
    if lp_period < 4 or hp_period <= lp_period:
        raise ValueError("hp_period > lp_period >= 4 is required")
    if not math.isfinite(order_fraction) or not 0.0 < order_fraction <= 1.0:
        raise ValueError("order_fraction must be finite and <= 1")


def next_stop(
    direction: str,
    previous_stop: float,
    favorable_price: float,
    atr: float,
    multiple: float,
) -> float:
    """Return a trailing stop which can only move in the favorable direction."""
    values = (previous_stop, favorable_price, atr, multiple)
    if not all(math.isfinite(value) for value in values) or atr <= 0.0 or multiple <= 0.0:
        raise ValueError("stop inputs must be finite with positive ATR and multiple")
    if direction == "LONG":
        return max(previous_stop, favorable_price - atr * multiple)
    if direction == "SHORT":
        return min(previous_stop, favorable_price + atr * multiple)
    raise ValueError("direction must be LONG or SHORT")


class EhlersRoofingFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hp_period: PositiveInt = 48
    lp_period: PositiveInt = 10
    ema_period: PositiveInt = 200
    atr_period: PositiveInt = 14
    atr_stop_multiple: PositiveFloat = 2.0
    max_hold_bars: PositiveInt = 96
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class EhlersRoofingFilter(Strategy):
    """Trade Roofing Filter zero crosses inside an EMA trend regime.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries happen only when flat with no pending orders. The
    source trailing ATR stop, opposite-signal close and maximum hold exits close
    reduce-only and latch (cancel open orders, keep closing) until actually flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, exit latch, and an
    immediate close for a net position without a strategy stop level.
    """

    def __init__(self, config: EhlersRoofingFilterConfig) -> None:
        validate_parameters(config.hp_period, config.lp_period, config.order_fraction)
        if min(config.ema_period, config.atr_period, config.max_hold_bars) < 4:
            raise ValueError("indicator and holding periods must be at least 4")
        if config.atr_stop_multiple < 0.1:
            raise ValueError("atr_stop_multiple must be at least 0.1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.filter = RoofingFilterState(config.hp_period, config.lp_period)
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self.previous_filter: float | None = None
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
            self.previous_filter = self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        prior = self.previous_filter
        current = self._update(bar)
        self.previous_filter = current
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
        ready = prior is not None and self.ema.initialized and self.atr.initialized
        if not ready:
            return
        close = bar.close.as_double()
        direction = roofing_direction(prior, current, close, self.ema.value)
        if long or short:
            if self._pending():
                return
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
            self.stop_price = next_stop(
                "LONG" if long else "SHORT",
                self.stop_price,
                bar.high.as_double() if long else bar.low.as_double(),
                self.atr.value,
                self.config.atr_stop_multiple,
            )
            return
        if self._pending():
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
        current = self.filter.update(close)
        self.ema.update_raw(close)
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        return current

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        if self.atr.value <= 0.0:
            return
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
        self.filter = RoofingFilterState(self.config.hp_period, self.config.lp_period)
        self.ema.reset()
        self.atr.reset()
        self.previous_filter = None
        self.stop_price = 0.0
        self.hold_bars = 0
        self._exit_pending = False
