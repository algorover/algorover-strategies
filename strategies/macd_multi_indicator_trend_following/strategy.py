from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-multi-indicator-trend-following"


def session_contains(
    ts_event_ns: int,
    *,
    bar_minutes: int,
    start_minute: int,
    end_minute: int,
    utc_offset_minutes: int = 0,
) -> bool:
    """Return whether the source bar opening time belongs to a Pine session."""
    bar_close = datetime.fromtimestamp(ts_event_ns / 1_000_000_000, tz=timezone.utc)
    local_open = bar_close + timedelta(minutes=utc_offset_minutes - bar_minutes)
    minute = local_open.hour * 60 + local_open.minute
    return start_minute <= minute < end_minute


def trend_direction(
    *,
    histogram: float,
    close: float,
    low: float,
    high: float,
    ema: float,
    jaw: float,
    lips: float,
    in_entry_session: bool,
) -> str | None:
    """Return the FMZ trend direction, or None when its factors do not align."""
    if (
        in_entry_session
        and histogram > 0.0
        and close > lips
        and low > lips
        and close > ema
        and lips > jaw
    ):
        return "LONG"
    if (
        in_entry_session
        and histogram < 0.0
        and close < lips
        and high < lips
        and close < ema
        and lips < jaw
    ):
        return "SHORT"
    return None


def exit_requested(
    *,
    position: str,
    close: float,
    lips: float,
    histogram: float,
    in_exit_session: bool,
) -> bool:
    """Return whether FMZ places its lips-priced exit order on this close."""
    if position == "LONG":
        return close < lips or histogram <= 0.0 or in_exit_session
    if position == "SHORT":
        return close > lips or histogram >= 0.0 or in_exit_session
    return False


class _SmoothedMovingAverage:
    """Reproduce the recursively smoothed moving average used by Pine code."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        if not self.initialized:
            if len(self.values) == self.period:
                self.value = sum(self.values) / self.period
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + value) / self.period

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0
        self.initialized = False


class MacdMultiIndicatorTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the 30-minute MACD, EMA, and Alligator strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    ema_length: PositiveInt = 200
    jaw_length: PositiveInt = 13
    teeth_length: PositiveInt = 8
    lips_length: PositiveInt = 5
    jaw_offset: int = 8
    teeth_offset: int = 5
    lips_offset: int = 3
    simple_oscillator: bool = False
    simple_signal: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    session_utc_offset_minutes: int = 0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.014672


class MacdMultiIndicatorTrendFollowing(Strategy):
    """Bar-based migration of FMZ strategy 426837.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy fixed 1 HYPE mapped to an
    order fraction at the benchmark-window median price). The source one-order netting
    reversal is replaced by a reduce-only close first; the new entry is deferred until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    lips-priced exit has no bounded loss; a percent stop from the actual average entry is
    added (restart-safe; a net position without a strategy position record is closed) and
    latches (cancel open orders, keep closing reduce-only) until actually flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    added average-entry percent stop and exit latch.
    """

    def __init__(self, config: MacdMultiIndicatorTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.simple_oscillator or config.simple_signal:
            raise ValueError("This migration currently represents the FMZ EMA defaults only")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.fast = ExponentialMovingAverage(config.fast_length)
        self.slow = ExponentialMovingAverage(config.slow_length)
        self.signal = ExponentialMovingAverage(config.signal_smoothing)
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.jaw = _SmoothedMovingAverage(config.jaw_length)
        self.teeth = _SmoothedMovingAverage(config.teeth_length)
        self.lips = _SmoothedMovingAverage(config.lips_length)
        self.pending_exit_price: float | None = None
        self.pending_exit_side: str | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        hl2 = (high + low) / 2.0

        exiting = False
        if trade:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None
            exiting = self._risk_exit(low=low, high=high)
            if not exiting:
                self._fill_pending_exit(low=low, high=high)

        self.fast.update_raw(close)
        self.slow.update_raw(close)
        self.ema.update_raw(close)
        self.jaw.update_raw(hl2)
        self.teeth.update_raw(hl2)
        self.lips.update_raw(hl2)
        if not self._indicators_ready():
            return

        macd = self.fast.value - self.slow.value
        self.signal.update_raw(macd)
        if not self.signal.initialized or not trade or exiting or self._has_pending_orders():
            return

        histogram = macd - self.signal.value
        in_entry_session = session_contains(
            bar.ts_event,
            bar_minutes=30,
            start_minute=9 * 60 + 20,
            end_minute=15 * 60 + 15,
            utc_offset_minutes=self.config.session_utc_offset_minutes,
        )
        in_exit_session = session_contains(
            bar.ts_event,
            bar_minutes=30,
            start_minute=15 * 60 + 15,
            end_minute=15 * 60 + 30,
            utc_offset_minutes=self.config.session_utc_offset_minutes,
        )
        direction = trend_direction(
            histogram=histogram,
            close=close,
            low=low,
            high=high,
            ema=self.ema.value,
            jaw=self.jaw.value,
            lips=self.lips.value,
            in_entry_session=in_entry_session,
        )
        position = self._position()

        if direction is not None and direction != position:
            self.pending_exit_price = None
            self.pending_exit_side = None
            self._stage(direction, close, position)
            return
        if exit_requested(
            position=position,
            close=close,
            lips=self.lips.value,
            histogram=histogram,
            in_exit_session=in_exit_session,
        ):
            self._request_exit(position, close=close, lips=self.lips.value)

    def _risk_exit(self, *, low: float, high: float) -> bool:
        """Run the percent stop and exit latch; True while an exit is in progress."""
        position = self._position()
        in_position = position != "FLAT"
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            high, low, position == "LONG",
        )
        if not (self._exit_pending or stop_hit):
            return False
        self.pending_exit_price = None
        self.pending_exit_side = None
        return self._latch_exit(in_position)

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _stage(self, direction: str, price: float, position: str) -> None:
        if position != "FLAT":
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(direction, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(direction, price)

    def _indicators_ready(self) -> bool:
        return (
            self.fast.initialized
            and self.slow.initialized
            and self.ema.initialized
            and self.jaw.initialized
            and self.teeth.initialized
            and self.lips.initialized
        )

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _request_exit(self, position: str, *, close: float, lips: float) -> None:
        self.pending_exit_side = position
        self.pending_exit_price = lips
        marketable = (position == "LONG" and close >= lips) or (position == "SHORT" and close <= lips)
        if marketable:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.pending_exit_side = None
            self.pending_exit_price = None

    def _fill_pending_exit(self, *, low: float, high: float) -> None:
        if self.pending_exit_price is None or self.pending_exit_side is None:
            return
        position = self._position()
        if position != self.pending_exit_side:
            self.pending_exit_price = None
            self.pending_exit_side = None
            return
        touched = (
            position == "LONG" and high >= self.pending_exit_price
        ) or (
            position == "SHORT" and low <= self.pending_exit_price
        )
        if touched:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.pending_exit_price = None
            self.pending_exit_side = None

    def _has_pending_orders(self) -> bool:
        return self._has_pending()

    def _enter(self, direction: str, price: float) -> None:
        """Submit a managed-size market entry; only called when flat."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.ema.reset()
        self.jaw.reset()
        self.teeth.reset()
        self.lips.reset()
        self.pending_exit_price = None
        self.pending_exit_side = None
        self._exit_pending = False
        self._deferred_entry = None
