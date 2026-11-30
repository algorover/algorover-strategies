from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-moving-average-tracking"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


class DynamicMovingAverageTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the hourly high/low EMA tracking strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    active_start: str = "2018-01-01T00:00:00+00:00"
    active_end: str = "2041-12-31T00:00:00+00:00"
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class DynamicMovingAverageTracking(Strategy):
    """Buy below the low-price EMA and exit above the high-price EMA.

    This ports FMZ 434184 without the commented-out short branch. Pine evaluates
    historical hourly bars at bar close, so both EMAs include the current bar
    before the entry and exit conditions are evaluated.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    is checked on completed bars from the actual average fill and latches a reduce-only exit
    until flat with no pending orders.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    ``order_quantity``; stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicMovingAverageTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_high = ExponentialMovingAverage(int(config.period))
        self._ema_low = ExponentialMovingAverage(int(config.period))
        self._active_start_ns = self._parse_timestamp_ns(config.active_start)
        self._active_end_ns = self._parse_timestamp_ns(config.active_end)
        if self._active_start_ns >= self._active_end_ns:
            raise ValueError("active_start must be earlier than active_end")

    @staticmethod
    def _parse_timestamp_ns(value: str) -> int:
        """Return a timezone-aware ISO-8601 timestamp as Unix nanoseconds."""

        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            raise ValueError("active timestamps must include a timezone")
        return int(parsed.astimezone(timezone.utc).timestamp() * 1_000_000_000)

    @staticmethod
    def _signal(close: float, ema_high: float, ema_low: float) -> tuple[bool, bool]:
        """Return ``(enter_long, exit_long)`` for the current completed bar."""

        return close < ema_low, close > ema_high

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        blocked, is_long = self._guard(bar)
        if blocked or signals is None or self._has_pending():
            return

        enter_long, exit_long = signals
        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter_long(bar.close.as_double())

    def _guard(self, bar: Bar) -> tuple[bool, bool]:
        """Run the stop/latch path. Returns (blocked, is_long)."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if is_short or self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            # A net short is never opened by this long-only strategy; close it reduce-only.
            if self._latch_exit(in_position):
                return True, is_long
            return False, False
        return False, is_long

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema_high.update_raw(high)
        self._ema_low.update_raw(low)
        if not (self._ema_high.initialized and self._ema_low.initialized):
            return None
        if not trade:
            return None

        enter_long, exit_long = self._signal(
            close,
            float(self._ema_high.value),
            float(self._ema_low.value),
        )
        in_date_range = self._active_start_ns <= bar.ts_event < self._active_end_ns
        return enter_long and in_date_range, exit_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ema_high.reset()
        self._ema_low.reset()
