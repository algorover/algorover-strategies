from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class MaSlopeValue:
    """Return the current SMA, its source slope, and the cross-under event."""

    moving_average: float
    slope: float
    crossed_below: bool


class MaSlopeState:
    """Calculate the current SMA and the SMA shifted by the source window."""

    def __init__(self, ma_length: int, window_size: int) -> None:
        if ma_length <= 0:
            raise ValueError("ma_length must be positive")
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.ma_length = ma_length
        self.window_size = window_size
        self._closes: deque[float] = deque(maxlen=ma_length + window_size)
        self._previous_close: float | None = None
        self._previous_ma: float | None = None

    @property
    def initialized(self) -> bool:
        """Return whether both the current and shifted averages are available."""
        return len(self._closes) == self._closes.maxlen

    def update(self, close: float) -> MaSlopeValue | None:
        """Consume one completed close and return the initialized source values."""
        if not isfinite(close) or close <= 0.0:
            raise ValueError("close must be finite and positive")
        self._closes.append(close)
        if not self.initialized:
            self._previous_close = close
            return None

        closes = list(self._closes)
        moving_average = sum(closes[-self.ma_length :]) / self.ma_length
        shifted_end = -self.window_size
        shifted_start = -(self.ma_length + self.window_size)
        previous_average = sum(closes[shifted_start:shifted_end]) / self.ma_length
        slope = (moving_average - previous_average) / self.window_size
        crossed_below = (
            self._previous_close is not None
            and self._previous_ma is not None
            and self._previous_close >= self._previous_ma
            and close < moving_average
        )
        self._previous_close = close
        self._previous_ma = moving_average
        return MaSlopeValue(moving_average, slope, crossed_below)

    def reset(self) -> None:
        """Clear all rolling price state."""
        self._closes.clear()
        self._previous_close = None
        self._previous_ma = None


class CloseStopState:
    """Model the source stop, which is replaced from each completed close."""

    def __init__(self, trailing_stop_percentage: float) -> None:
        if trailing_stop_percentage <= 0.0:
            raise ValueError("trailing_stop_percentage must be positive")
        self.stop_fraction = trailing_stop_percentage * 0.01
        self.stop_price: float | None = None

    def update(self, close: float) -> float:
        """Replace the active stop instead of applying a monotonic trail."""
        self.stop_price = close * (1.0 - self.stop_fraction)
        return self.stop_price

    def triggered(self, low: float) -> bool:
        """Return whether a bar traded through the stop active from the prior bar."""
        return self.stop_price is not None and low <= self.stop_price

    def reset(self) -> None:
        """Clear the active stop."""
        self.stop_price = None


def should_enter_long(
    value: MaSlopeValue,
    *,
    close: float,
    low: float,
    min_slope: float,
    stop_loss_occurred: bool,
    reentry_percentage: float,
) -> bool:
    """Return the source long-entry decision for an initialized bar."""
    if value.slope <= min_slope or close <= value.moving_average:
        return False
    if not stop_loss_occurred:
        return True
    reentry_level = value.moving_average * (1.0 + reentry_percentage * 0.01)
    return low < reentry_level and close < reentry_level


STRATEGY_SLUG = "ma-slope-trailing-reentry"


class MaSlopeTrailingReentryConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MA-slope long-only migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    window_size: PositiveInt = 10
    ma_length: PositiveInt = 150
    min_slope: float = 0.001
    trailing_stop_percentage: PositiveFloat = 2.8
    reentry_percentage: PositiveFloat = 4.2
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MaSlopeTrailingReentry(Strategy):
    """Trade the source long-only SMA slope, stop, and re-entry lifecycle.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy
    ``notional_fraction`` 1.0 maps to ``order_fraction`` 1.0 at venue leverage 1 with
    envelope 1.0, so new entries are rejected while current equity is below initial
    capital). The source close-replaced stop is kept, but because it is re-anchored
    to every close it is not a loss floor; V3 adds ``stop_loss_pct`` from the actual
    average entry price, checked on completed bars. That breach (like the source stop)
    arms the source post-stop re-entry band, cancels open orders and closes
    reduce-only through a persistent latch until actually flat with nothing pending,
    with no entry on that path. A position without a strategy position record (for
    example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: MaSlopeTrailingReentryConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required = config.bar_type.spec.timedelta * (config.ma_length + config.window_size)
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.indicator = MaSlopeState(config.ma_length, config.window_size)
        self.close_stop = CloseStopState(float(config.trailing_stop_percentage))
        self.stop_loss_occurred = False
        self._exit_pending = False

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
            self.indicator.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._trade(bar)

    def _trade(self, bar: Bar) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        # The source updates the indicator exactly once per bar on every path.
        value = self.indicator.update(close)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar.high.as_double(), low, is_long=is_long)
        if stop_hit:
            # Treated like the source stop: arm the post-stop re-entry band.
            self.stop_loss_occurred = True
            self.close_stop.reset()
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        pending = self._has_pending()

        # The stop evaluated on this bar was created from the prior completed close.
        if is_long and self.close_stop.triggered(low) and not pending:
            self.close_all_positions(trade_id, reduce_only=True)
            self.close_stop.reset()
            self.stop_loss_occurred = True
            return

        if value is None:
            return
        if value.crossed_below:
            if is_long and not pending:
                self.close_all_positions(trade_id, reduce_only=True)
            self.stop_loss_occurred = False
            self.close_stop.reset()
            return

        if not is_long and not pending and should_enter_long(
            value,
            close=close,
            low=low,
            min_slope=self.config.min_slope,
            stop_loss_occurred=self.stop_loss_occurred,
            reentry_percentage=float(self.config.reentry_percentage),
        ):
            self._enter(close)
            self.stop_loss_occurred = False
            return

        if is_long:
            self.close_stop.update(close)
        else:
            self.close_stop.reset()

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Missing strategy position record or an unexpected short: exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.indicator.reset()
        self.close_stop.reset()
        self.stop_loss_occurred = False

    def on_reset(self) -> None:
        self.indicator.reset()
        self.close_stop.reset()
        self.stop_loss_occurred = False
        self._exit_pending = False
