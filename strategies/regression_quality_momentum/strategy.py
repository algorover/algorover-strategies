"""Regression slope multiplied by fit quality as a trend signal."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "regression-quality-momentum"


def quality_direction(*, score: float, close: float, ema: float) -> str | None:
    """Map a positive/negative quality-trend score to an EMA-aligned direction."""
    if score > 0.0 and close > ema:
        return "LONG"
    if score < 0.0 and close < ema:
        return "SHORT"
    return None


def regression_quality_score(closes: list[float]) -> float:
    """Return OLS log-price slope times R-squared for a complete lookback."""
    count = len(closes)
    x_mean = (count - 1) / 2.0
    values = [log(value) for value in closes]
    y_mean = sum(values) / count
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values)) / denominator
    intercept = y_mean - slope * x_mean
    total = sum((value - y_mean) ** 2 for value in values)
    residual = sum((value - (intercept + slope * index)) ** 2 for index, value in enumerate(values))
    return slope * (0.0 if total == 0.0 else 1.0 - residual / total)


class RegressionQualityMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    regression_period: PositiveInt = 34
    ema_period: PositiveInt = 200
    atr_period: PositiveInt = 14
    atr_stop_multiple: PositiveFloat = 2.0
    max_hold_bars: PositiveInt = 120
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96


class RegressionQualityMomentum(Strategy):
    """Regression-quality trend signal adapted from ETF momentum ranking.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The ATR stop set from the entry close is
    kept; after a restart with no local stop it is rebuilt from the actual
    ``avg_px_open`` and the current ATR, and a net position without a strategy position
    record is closed. Exits latch (cancel open orders, keep closing reduce-only) until
    actually flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: RegressionQualityMomentumConfig) -> None:
        super().__init__(config)
        if min(config.regression_period, config.ema_period, config.atr_period) < 4:
            raise ValueError("all indicator periods must be at least 4")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_stop_multiple < 0.1:
            raise ValueError("atr_stop_multiple must be at least 0.1")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self.closes: deque[float] = deque(maxlen=config.regression_period)
        self.stop_price = 0.0
        self.hold_bars = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop(); return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        ready = len(self.closes) == self.config.regression_period and self.ema.initialized and self.atr.initialized
        self._update(bar)
        long = self.portfolio.is_net_long(self.config.instrument_id)
        short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = long or short
        # Restart: rebuild the stop from the actual fill, or close when it cannot be rebuilt.
        unprotected = (
            in_position
            and not self._exit_pending
            and self.stop_price <= 0.0
            and not self._rebuild_stop(long=long)
        )
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            long = short = False
        if not ready or self._pending():
            return
        close = bar.close.as_double()
        direction = quality_direction(score=regression_quality_score(list(self.closes)), close=close, ema=self.ema.value)
        if long or short:
            self.hold_bars += 1
            stop_hit = (long and close <= self.stop_price) or (short and close >= self.stop_price)
            reverse = (long and direction == "SHORT") or (short and direction == "LONG")
            if stop_hit or reverse or self.hold_bars >= self.config.max_hold_bars:
                self._latch_exit(True)
                self.stop_price = 0.0; self.hold_bars = 0
            return
        if direction == "LONG" and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
        elif direction == "SHORT" and self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _rebuild_stop(self, *, long: bool) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions or not self.atr.initialized:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        distance = self.atr.value * float(self.config.atr_stop_multiple)
        self.stop_price = entry - distance if long else entry + distance
        return True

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

    def _update(self, bar: Bar) -> None:
        self.ema.update_raw(bar.close.as_double())
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())
        self.closes.append(bar.close.as_double())

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        self.stop_price = close - self.atr.value * float(self.config.atr_stop_multiple) if side == OrderSide.BUY else close + self.atr.value * float(self.config.atr_stop_multiple)
        self.hold_bars = 0
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

    def _qty(self, price: float):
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
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
