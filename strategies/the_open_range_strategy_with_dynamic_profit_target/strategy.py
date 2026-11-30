from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date
from datetime import datetime
from datetime import time
from datetime import timedelta
from datetime import timezone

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


STRATEGY_SLUG = "the-open-range-strategy-with-dynamic-profit-target"


@dataclass(frozen=True)
class OpenRangeDecision:
    """Return the source entry and exit conditions for one completed hour."""

    enter_long: bool = False
    exit_long: bool = False
    enter_short: bool = False
    exit_short: bool = False


class OpenRangeSignal:
    """Aggregate source base bars and evaluate its hourly Pine expressions."""

    def __init__(
        self,
        opening_range_minutes: int = 30,
        ma_period: int = 20,
        select_long: bool = True,
        select_short: bool = False,
    ) -> None:
        if opening_range_minutes <= 0 or opening_range_minutes % 15 != 0:
            raise ValueError("opening_range_minutes must be a positive multiple of 15")
        if opening_range_minutes > 90:
            raise ValueError("opening_range_minutes must not exceed the source session")
        if ma_period <= 0:
            raise ValueError("ma_period must be positive")
        self.opening_range_minutes = opening_range_minutes
        self.ma_period = ma_period
        self.select_long = select_long
        self.select_short = select_short
        self._hour_end: datetime | None = None
        self._hour_open: float | None = None
        self._hour_high: float | None = None
        self._hour_low: float | None = None
        self._hour_close: float | None = None
        self._range_day: date | None = None
        self._range_high: float | None = None
        self._range_low: float | None = None
        self._previous_close: float | None = None
        self._previous_range_high: float | None = None
        self._previous_range_low: float | None = None
        self._previous_ha_close: float | None = None
        self._previous_ma: float | None = None
        self._closes: deque[float] = deque(maxlen=ma_period)
        self._last_bar_time: datetime | None = None

    def update(
        self,
        bar_time: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> OpenRangeDecision | None:
        """Append one completed 15-minute bar and return an hourly decision."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if high < max(open_price, low, close) or low > min(open_price, high, close):
            raise ValueError("OHLC prices are inconsistent")
        utc_time = bar_time.astimezone(timezone.utc)
        if self._last_bar_time is not None and utc_time <= self._last_bar_time:
            raise ValueError("bars must be strictly ordered")
        if utc_time.minute not in (0, 15, 30, 45) or utc_time.second != 0:
            raise ValueError("bar_time must end on a 15-minute boundary")

        self._update_opening_range(utc_time, high, low)
        hour_end = self._hour_bucket_end(utc_time)
        decision = None
        if self._hour_end is not None and hour_end != self._hour_end:
            decision = self._complete_hour(self._hour_end)
            self._clear_hour()
        self._append_hour_bar(hour_end, open_price, high, low, close)
        self._last_bar_time = utc_time
        if utc_time == hour_end:
            decision = self._complete_hour(hour_end)
            self._clear_hour()
        return decision

    @staticmethod
    def _hour_bucket_end(bar_time: datetime) -> datetime:
        """Map a completed base bar to the enclosing UTC hour end."""
        if bar_time.minute == 0:
            return bar_time.replace(second=0, microsecond=0)
        return (bar_time.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))

    def _update_opening_range(self, bar_time: datetime, high: float, low: float) -> None:
        """Track bars whose intervals begin inside the 09:30 UTC opening range."""
        interval_start = bar_time - timedelta(minutes=15)
        range_start = datetime.combine(interval_start.date(), time(9, 30), timezone.utc)
        range_end = range_start + timedelta(minutes=self.opening_range_minutes)
        if not range_start <= interval_start < range_end:
            return
        if self._range_day != interval_start.date():
            self._range_day = interval_start.date()
            self._range_high = high
            self._range_low = low
            return
        self._range_high = max(self._range_high if self._range_high is not None else high, high)
        self._range_low = min(self._range_low if self._range_low is not None else low, low)

    def _append_hour_bar(
        self,
        hour_end: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> None:
        if self._hour_end is None:
            self._hour_end = hour_end
            self._hour_open = open_price
            self._hour_high = high
            self._hour_low = low
        else:
            self._hour_high = max(self._hour_high if self._hour_high is not None else high, high)
            self._hour_low = min(self._hour_low if self._hour_low is not None else low, low)
        self._hour_close = close

    def _complete_hour(self, hour_end: datetime) -> OpenRangeDecision:
        """Evaluate cross conditions using the completed aggregate and current SMA."""
        assert self._hour_open is not None
        assert self._hour_high is not None
        assert self._hour_low is not None
        assert self._hour_close is not None
        close = self._hour_close
        ha_close = (self._hour_open + self._hour_high + self._hour_low + close) / 4.0
        self._closes.append(close)
        moving_average = (
            sum(self._closes) / self.ma_period
            if len(self._closes) == self.ma_period
            else None
        )
        range_ready = self._range_day == hour_end.date()
        high_range = self._range_high if range_ready else None
        low_range = self._range_low if range_ready else None
        in_trade_hour = hour_end.hour == 11 and hour_end.minute == 0

        cross_above_high = self._cross_above(
            close,
            high_range,
            self._previous_close,
            self._previous_range_high,
        )
        cross_below_high = self._cross_below(
            close,
            high_range,
            self._previous_close,
            self._previous_range_high,
        )
        cross_below_low = self._cross_below(
            close,
            low_range,
            self._previous_close,
            self._previous_range_low,
        )
        cross_above_low = self._cross_above(
            close,
            low_range,
            self._previous_close,
            self._previous_range_low,
        )
        cross_below_ma = self._cross_below(
            close,
            moving_average,
            self._previous_close,
            self._previous_ma,
        )
        cross_ha_above_ma = self._cross_above(
            ha_close,
            moving_average,
            self._previous_ha_close,
            self._previous_ma,
        )
        decision = OpenRangeDecision(
            enter_long=bool(in_trade_hour and self.select_long and cross_above_high),
            exit_long=bool(cross_below_high or cross_below_ma),
            enter_short=bool(in_trade_hour and self.select_short and cross_below_low),
            exit_short=bool(cross_above_low or cross_ha_above_ma),
        )
        self._previous_close = close
        self._previous_range_high = high_range
        self._previous_range_low = low_range
        self._previous_ha_close = ha_close
        self._previous_ma = moving_average
        return decision

    @staticmethod
    def _cross_above(
        current: float,
        level: float | None,
        previous: float | None,
        previous_level: float | None,
    ) -> bool:
        return (
            level is not None
            and previous is not None
            and previous_level is not None
            and current > level
            and previous <= previous_level
        )

    @staticmethod
    def _cross_below(
        current: float,
        level: float | None,
        previous: float | None,
        previous_level: float | None,
    ) -> bool:
        return (
            level is not None
            and previous is not None
            and previous_level is not None
            and current < level
            and previous >= previous_level
        )

    def _clear_hour(self) -> None:
        self._hour_end = None
        self._hour_open = None
        self._hour_high = None
        self._hour_low = None
        self._hour_close = None

    def reset(self) -> None:
        """Clear all aggregates and crossover history."""
        self.__init__(
            opening_range_minutes=self.opening_range_minutes,
            ma_period=self.ma_period,
            select_long=self.select_long,
            select_short=self.select_short,
        )


class OpenRangeDynamicProfitTargetStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    opening_range_minutes: PositiveInt = 30
    ma_period: PositiveInt = 20
    select_long: bool = True
    select_short: bool = False
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767095


class OpenRangeDynamicProfitTargetStrategy(Strategy):
    """Trade hourly opening-range crosses reconstructed from 15-minute bars.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source fixed
    ``quantity`` 1 BTC at venue leverage 10 maps to ``order_fraction`` at the
    benchmark-window median close). A reversal (only possible with ``select_short``)
    closes reduce-only first and opens the new side only in ``on_position_closed`` once
    flat with no pending orders, instead of the source double-quantity order. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    15-minute bar breaches the percentage from the actual average entry, then latches
    until flat with nothing pending.
    """

    def __init__(self, config: OpenRangeDynamicProfitTargetStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal = OpenRangeSignal(
            opening_range_minutes=int(config.opening_range_minutes),
            ma_period=int(config.ma_period),
            select_long=config.select_long,
            select_short=config.select_short,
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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        decision = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if not allow_orders or decision is None or self._has_pending():
            return
        close = bar.close.as_double()
        if decision.enter_long and not is_long:
            self._open(OrderSide.BUY, close, in_position)
            return
        if decision.enter_short and not is_short:
            self._open(OrderSide.SELL, close, in_position)
            return
        if is_long and decision.exit_long:
            self.close_all_positions(iid, reduce_only=True)
            return
        if is_short and decision.exit_short:
            self.close_all_positions(iid, reduce_only=True)

    def _update_signal(self, bar: Bar) -> OpenRangeDecision | None:
        return self.signal.update(
            datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc),
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _open(self, side: OrderSide, price: float, in_position: bool) -> None:
        """Enter when flat; otherwise close reduce-only first and enter once flat."""
        if in_position:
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

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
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
        self.signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
