"""Ehlers Instantaneous Trendline signal and native strategy adapter."""

from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ehlers-instantaneous-trendline"

class InstantaneousTrendState:
    """Incrementally calculate Ehlers' fixed-alpha ITrend and trigger."""

    def __init__(self, alpha: float) -> None:
        if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be finite and between zero and one")
        self.alpha = float(alpha)
        self.prices: deque[float] = deque(maxlen=3)
        self.values: deque[float] = deque(maxlen=3)
        self.bar_count = 0

    def update(self, price: float) -> tuple[float, float]:
        """Consume one price without look-ahead and return (ITrend, trigger)."""
        if not math.isfinite(price):
            raise ValueError("price must be finite")
        self.prices.append(float(price))
        self.bar_count += 1
        if len(self.prices) < 3:
            value = float(price)
        elif self.bar_count < 7 or len(self.values) < 2:
            value = (
                self.prices[-1] + 2.0 * self.prices[-2] + self.prices[-3]
            ) / 4.0
        else:
            a = self.alpha
            value = (
                (a - a * a / 4.0) * self.prices[-1]
                + 0.5 * a * a * self.prices[-2]
                - (a - 0.75 * a * a) * self.prices[-3]
                + 2.0 * (1.0 - a) * self.values[-1]
                - (1.0 - a) ** 2 * self.values[-2]
            )
        self.values.append(value)
        lag_two = self.values[-3] if len(self.values) >= 3 else value
        return value, 2.0 * value - lag_two

    def reset(self) -> None:
        self.prices.clear()
        self.values.clear()
        self.bar_count = 0


def itrend_direction(
    previous_trigger: float,
    previous_itrend: float,
    trigger: float,
    itrend: float,
    close: float,
    ema: float,
) -> str | None:
    """Return an ITrend trigger cross only inside the matching EMA regime."""
    if previous_trigger <= previous_itrend and trigger > itrend and close > ema:
        return "LONG"
    if previous_trigger >= previous_itrend and trigger < itrend and close < ema:
        return "SHORT"
    return None


def validate_parameters(
    trend_period: int,
    ema_period: int,
    order_fraction: float,
) -> None:
    """Validate indicator periods and the maximum order fraction."""
    if min(trend_period, ema_period) < 4:
        raise ValueError("indicator periods must be at least 4")
    if not math.isfinite(order_fraction) or not 0.0 < order_fraction <= 1.0:
        raise ValueError("order_fraction must be finite and <= 1")


def position_actions(
    direction: str | None,
    is_long: bool,
    is_short: bool,
) -> tuple[bool, str | None]:
    """Return whether to close and which side to enter on this signal bar."""
    if is_long and direction == "SHORT":
        return True, "SHORT"
    if is_short and direction == "LONG":
        return True, "LONG"
    if not is_long and not is_short and direction in {"LONG", "SHORT"}:
        return False, direction
    return False, None


class EhlersInstantaneousTrendlineConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_period: PositiveInt = 20
    ema_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.73


class EhlersInstantaneousTrendline(Strategy):
    """Trade ITrend/trigger crosses in an EMA regime.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite qualified signal closes the open position
    reduce-only first and defers the new entry until on_position_closed proves the
    account flat with no pending orders. The added stop_loss_pct loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EhlersInstantaneousTrendlineConfig) -> None:
        validate_parameters(
            config.trend_period,
            config.ema_period,
            config.order_fraction,
        )
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.itrend = InstantaneousTrendState(2.0 / (config.trend_period + 1.0))
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.previous_itrend: float | None = None
        self.previous_trigger: float | None = None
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
            self.previous_itrend, self.previous_trigger = self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        prior_itrend = self.previous_itrend
        prior_trigger = self.previous_trigger
        current_itrend, current_trigger = self._update(bar)
        self.previous_itrend = current_itrend
        self.previous_trigger = current_trigger
        long = self.portfolio.is_net_long(self.config.instrument_id)
        short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = long or short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            long = short = False
        if (
            prior_itrend is None
            or prior_trigger is None
            or not self.ema.initialized
        ):
            return

        close = bar.close.as_double()
        direction = itrend_direction(
            prior_trigger,
            prior_itrend,
            current_trigger,
            current_itrend,
            close,
            self.ema.value,
        )
        if self._pending():
            return
        close_position, enter_direction = position_actions(direction, long, short)
        side = None if enter_direction is None else (
            OrderSide.BUY if enter_direction == "LONG" else OrderSide.SELL
        )
        if close_position:
            # Reverse by closing first; the entry opens only once flat with nothing pending.
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._pending():
            return
        self._enter(side, price)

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
        if self._pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update(self, bar: Bar) -> tuple[float, float]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        result = self.itrend.update((high + low) / 2.0)
        self.ema.update_raw(close)
        return result

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        quantity = self._quantity(close)
        if quantity is None:
            return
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
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.itrend.reset()
        self.ema.reset()
        self.previous_itrend = None
        self.previous_trigger = None
        self._exit_pending = False
        self._deferred_entry = None
