"""Trend Trigger Factor calculations and completed-bar regime rules."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trend-trigger-factor-regime"


class TrendTriggerFactor:
    """Incrementally calculate TTF from two non-overlapping bar windows."""

    def __init__(self, period: int) -> None:
        if isinstance(period, bool) or not isinstance(period, int) or period < 4:
            raise ValueError("period must be an integer of at least 4")
        self.period = period
        self.highs: deque[float] = deque(maxlen=2 * period)
        self.lows: deque[float] = deque(maxlen=2 * period)

    def update(self, high: float, low: float) -> float | None:
        """Consume one completed bar and return TTF after two windows fill."""
        if not all(math.isfinite(value) for value in (high, low)):
            raise ValueError("bar values must be finite")
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        self.highs.append(float(high))
        self.lows.append(float(low))
        if len(self.highs) < 2 * self.period:
            return None
        highs = tuple(self.highs)
        lows = tuple(self.lows)
        prior_highs, recent_highs = highs[: self.period], highs[self.period :]
        prior_lows, recent_lows = lows[: self.period], lows[self.period :]
        buy_power = max(recent_highs) - min(prior_lows)
        sell_power = max(prior_highs) - min(recent_lows)
        denominator = buy_power + sell_power
        if denominator == 0.0:
            return 0.0
        return 200.0 * (buy_power - sell_power) / denominator

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()


def validate_parameters(
    ttf_period: int,
    ema_period: int,
    entry_threshold: float,
    exit_threshold: float,
    order_fraction: float,
) -> None:
    """Validate indicator periods, hysteresis thresholds, and exposure."""
    for name, period in (("ttf_period", ttf_period), ("ema_period", ema_period)):
        if isinstance(period, bool) or not isinstance(period, int) or period < 4:
            raise ValueError(f"{name} must be an integer of at least 4")
    numeric = (entry_threshold, exit_threshold, order_fraction)
    if any(isinstance(value, bool) or not math.isfinite(value) for value in numeric):
        raise ValueError("thresholds and order_fraction must be finite numbers")
    if entry_threshold <= 0.0:
        raise ValueError("entry_threshold must be positive")
    if exit_threshold < 0.0 or exit_threshold >= entry_threshold:
        raise ValueError("exit_threshold must be in [0, entry_threshold)")
    if not 0.0 < order_fraction <= 1.0:
        raise ValueError("order_fraction must be in (0, 1]")


def ttf_cross_actions(
    previous_ttf: float,
    ttf: float,
    close: float,
    ema: float,
    is_long: bool,
    is_short: bool,
    entry_threshold: float,
    exit_threshold: float,
) -> tuple[bool, str | None]:
    """Return close and entry actions for completed TTF threshold crosses."""
    long_entry = (
        previous_ttf <= entry_threshold
        and ttf > entry_threshold
        and close > ema
    )
    short_entry = (
        previous_ttf >= -entry_threshold
        and ttf < -entry_threshold
        and close < ema
    )
    if is_long:
        if short_entry:
            return True, "SHORT"
        if previous_ttf >= exit_threshold and ttf < exit_threshold:
            return True, None
        return False, None
    if is_short:
        if long_entry:
            return True, "LONG"
        if previous_ttf <= -exit_threshold and ttf > -exit_threshold:
            return True, None
        return False, None
    if long_entry:
        return False, "LONG"
    if short_entry:
        return False, "SHORT"
    return False, None


class TrendTriggerFactorRegimeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ttf_period: PositiveInt = 20
    ema_period: PositiveInt = 300
    entry_threshold: PositiveFloat = 75.0
    exit_threshold: float = 0.0
    warmup_days: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class TrendTriggerFactorRegime(Strategy):
    """Trade completed-bar TTF crosses only in the matching EMA regime.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.5 maps to ``leverage x order_fraction``).
    The source has no loss exit; the added ``stop_loss_pct`` (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry (``avg_px_open``), then latches (cancel orders, keep closing) until flat with
    nothing pending; a position without a strategy record is closed the same way. A
    reversal closes first and opens the new side only after ``on_position_closed``
    proves the account flat.
    """

    def __init__(self, config: TrendTriggerFactorRegimeConfig) -> None:
        super().__init__(config)
        validate_parameters(
            config.ttf_period,
            config.ema_period,
            config.entry_threshold,
            config.exit_threshold,
            config.order_fraction,
        )
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.ttf = TrendTriggerFactor(config.ttf_period)
        self.ema: float | None = None
        self.previous_ttf: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            current_ttf, _ = self._update(data)
            if current_ttf is not None:
                self.previous_ttf = current_ttf

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        prior_ttf = self.previous_ttf
        current_ttf, ema = self._update(bar)
        if current_ttf is not None:
            self.previous_ttf = current_ttf
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if prior_ttf is None or current_ttf is None or self._has_pending():
            return
        close = bar.close.as_double()
        close_position, enter_direction = ttf_cross_actions(
            prior_ttf,
            current_ttf,
            close,
            ema,
            is_long,
            is_short,
            self.config.entry_threshold,
            self.config.exit_threshold,
        )
        if enter_direction is not None:
            side = OrderSide.BUY if enter_direction == "LONG" else OrderSide.SELL
            self._stage(side, close, opposite_open=close_position)
        elif close_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(self, bar: Bar) -> tuple[float | None, float]:
        close = bar.close.as_double()
        if self.ema is None:
            self.ema = close
        else:
            alpha = 2.0 / (self.config.ema_period + 1.0)
            self.ema = alpha * close + (1.0 - alpha) * self.ema
        value = self.ttf.update(bar.high.as_double(), bar.low.as_double())
        return value, self.ema

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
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

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ttf.reset()
        self.ema = None
        self.previous_ttf = None
        self._exit_pending = False
        self._deferred_entry = None
