from __future__ import annotations

from collections import deque
from datetime import date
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DZSessionBreakoutSignal:
    """Evaluate the source session and breakout expressions on completed bars."""

    def __init__(
        self,
        london_open_hour: int = 13,
        london_open_minute: int = 30,
        london_close_hour: int = 16,
        lookback_bars: int = 10,
    ) -> None:
        if not 0 <= london_open_hour <= 23:
            raise ValueError("london_open_hour must be between 0 and 23")
        if not 0 <= london_open_minute <= 59:
            raise ValueError("london_open_minute must be between 0 and 59")
        if not 0 <= london_close_hour <= 23:
            raise ValueError("london_close_hour must be between 0 and 23")
        if lookback_bars <= 0:
            raise ValueError("lookback_bars must be positive")
        self.london_open_hour = london_open_hour
        self.london_open_minute = london_open_minute
        self.london_close_hour = london_close_hour
        self.lookback_bars = lookback_bars
        self._previous_highs: deque[float] = deque(maxlen=lookback_bars)
        self._previous_lows: deque[float] = deque(maxlen=lookback_bars)
        self._day: date | None = None
        self._day_high: float | None = None
        self._daily_high: float | None = None
        self._week: tuple[int, int] | None = None
        self._week_high: float | None = None
        self._weekly_high: float | None = None
        self._last_time: datetime | None = None

    def update(self, bar_time: datetime, high: float, low: float) -> str | None:
        """Append one bar and return SHORT, LONG, or no entry direction."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        utc_time = bar_time.astimezone(timezone.utc)
        if self._last_time is not None and utc_time <= self._last_time:
            raise ValueError("bars must be strictly ordered")
        self._roll_higher_timeframes(utc_time.date(), high)

        enough_history = len(self._previous_highs) == self.lookback_bars
        new_lower_low = enough_history and low < min(self._previous_lows)
        new_higher_high = enough_history and high > max(self._previous_highs)
        breakout_above = any(
            level is not None and high > level
            for level in (self._daily_high, self._weekly_high)
        )
        # The FMZ source compares lows with higher-timeframe highs, not lows.
        breakout_below = any(
            level is not None and low < level
            for level in (self._daily_high, self._weekly_high)
        )
        in_session = (
            utc_time.hour >= self.london_open_hour
            and utc_time.hour < self.london_close_hour
        ) or (
            utc_time.hour == self.london_close_hour
            and utc_time.minute == 0
        )

        self._previous_highs.append(high)
        self._previous_lows.append(low)
        self._day_high = high if self._day_high is None else max(self._day_high, high)
        self._week_high = high if self._week_high is None else max(self._week_high, high)
        self._last_time = utc_time

        if in_session and breakout_above and new_lower_low:
            return "SHORT"
        if in_session and breakout_below and new_higher_high:
            return "LONG"
        return None

    def _roll_higher_timeframes(self, session_date: date, high: float) -> None:
        """Expose only completed UTC day and week highs to the current bar."""
        week = session_date.isocalendar()[:2]
        if self._day is None:
            self._day = session_date
            self._day_high = high
        elif session_date != self._day:
            self._daily_high = self._day_high
            self._day = session_date
            self._day_high = high
        if self._week is None:
            self._week = week
            self._week_high = high
        elif week != self._week:
            self._weekly_high = self._week_high
            self._week = week
            self._week_high = high

    def reset(self) -> None:
        """Clear rolling bars and completed higher-timeframe levels."""
        self._previous_highs.clear()
        self._previous_lows.clear()
        self._day = None
        self._day_high = None
        self._daily_high = None
        self._week = None
        self._week_high = None
        self._weekly_high = None
        self._last_time = None


STRATEGY_SLUG = "dz-session-breakout-strategy"


class DZSessionBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 451411 configuration with source numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    london_open_hour: int = 13
    london_open_minute: int = 30
    london_close_hour: int = 16
    lookback_bars: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 14
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00012


class DZSessionBreakoutStrategy(Strategy):
    """Trade the source's session-filtered daily and weekly high expressions.

    Managed runtime contract: one netting position. Openings go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. An
    opposite signal closes the open position reduce-only first and opens the new
    side only in ``on_position_closed`` once flat with no pending orders (the
    source submitted one doubled netting order). The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry, then latches (cancel orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces fixed
    quantity, close-then-open reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DZSessionBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal = DZSessionBreakoutSignal(
            london_open_hour=config.london_open_hour,
            london_open_minute=config.london_open_minute,
            london_close_hour=config.london_close_hour,
            lookback_bars=int(config.lookback_bars),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        direction = self.signal.update(
            bar_time,
            bar.high.as_double(),
            bar.low.as_double(),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position_side = self._position_side()
        in_position = position_side is not None
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=position_side == "LONG",
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            position_side = None
        if direction is None or self._has_pending_orders():
            return
        if position_side == direction:
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if position_side is not None:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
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

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
