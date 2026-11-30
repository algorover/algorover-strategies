from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


STRATEGY_SLUG = "five-day-high-low-breakout-price-channel"


@dataclass(frozen=True)
class ChannelLevels:
    """Highest two highs and lowest two lows from five completed UTC days."""

    highest: float
    second_highest: float
    lowest: float
    second_lowest: float


@dataclass(frozen=True)
class EntrySignal:
    """Return structure for a source entry signal and its reference levels."""

    side: str
    stop_level: float
    take_profit_level: float


class DailyChannel:
    """Aggregate source bars into completed UTC days without using the current day."""

    def __init__(self, lookback_days: int = 5) -> None:
        if lookback_days < 2:
            raise ValueError("lookback_days must be at least two")
        self.lookback_days = lookback_days
        self._completed: deque[tuple[float, float]] = deque(maxlen=lookback_days)
        self._current_date: date | None = None
        self._current_high = float("-inf")
        self._current_low = float("inf")

    def update(self, bar_time: datetime, high: float, low: float) -> ChannelLevels | None:
        """Update the daily aggregate and return levels from completed days only."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        bar_date = bar_time.astimezone(timezone.utc).date()
        if self._current_date is None:
            self._start_day(bar_date, high, low)
        elif bar_date < self._current_date:
            raise ValueError("bars must be processed in chronological order")
        elif bar_date > self._current_date:
            self._completed.append((self._current_high, self._current_low))
            self._start_day(bar_date, high, low)
        else:
            self._current_high = max(self._current_high, high)
            self._current_low = min(self._current_low, low)
        return self.levels()

    def levels(self) -> ChannelLevels | None:
        """Return sorted channel levels after the full lookback is available."""
        if len(self._completed) < self.lookback_days:
            return None
        highs = sorted((item[0] for item in self._completed), reverse=True)
        lows = sorted(item[1] for item in self._completed)
        return ChannelLevels(highs[0], highs[1], lows[0], lows[1])

    def reset(self) -> None:
        """Clear all completed and in-progress daily aggregates."""
        self._completed.clear()
        self._current_date = None
        self._current_high = float("-inf")
        self._current_low = float("inf")

    def _start_day(self, bar_date: date, high: float, low: float) -> None:
        self._current_date = bar_date
        self._current_high = high
        self._current_low = low


def source_entry_signal(
    close: float,
    levels: ChannelLevels,
    *,
    entry_factor_pct: float = 0.3,
    profit_target_pct: float = 0.5,
    hour: int,
) -> EntrySignal | None:
    """Return the FMZ entry signal evaluated at a source bar close."""
    if hour > 12:
        return None
    if close >= levels.highest * (1.0 + entry_factor_pct / 100.0):
        return EntrySignal(
            "BUY",
            levels.second_highest,
            levels.highest * (1.0 + (entry_factor_pct + profit_target_pct) / 100.0),
        )
    if close <= levels.lowest * (1.0 - entry_factor_pct / 100.0):
        return EntrySignal(
            "SELL",
            levels.second_lowest,
            levels.lowest * (1.0 - (entry_factor_pct + profit_target_pct) / 100.0),
        )
    return None


def source_should_exit(
    side: str,
    close: float,
    levels: ChannelLevels,
    *,
    entry_factor_pct: float = 0.3,
    profit_target_pct: float = 0.5,
    hour: int,
) -> bool:
    """Return whether the source closes an existing position on this bar."""
    if hour == 14:
        return True
    target_offset = (entry_factor_pct + profit_target_pct) / 100.0
    if side == "LONG":
        return close < levels.second_highest or close > levels.highest * (1.0 + target_offset)
    if side == "SHORT":
        return close > levels.second_lowest or close < levels.lowest * (1.0 - target_offset)
    raise ValueError("side must be LONG or SHORT")


class FiveDayHighLowBreakoutPriceChannelConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """FMZ 426607 configuration with source trading and display defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    entry_factor_pct: PositiveFloat = 0.3
    profit_target_pct: PositiveFloat = 0.5
    lookback_days: PositiveInt = 5
    display_width: int = 2
    trade_type: str = "BOTH"
    debug_display: str = "NO"
    warmup_days: PositiveInt = 6
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.06394
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.07673


class FiveDayHighLowBreakoutPriceChannel(Strategy):
    """Migration preserving the source daily channel and close-based exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed ``quantity`` maps to ``order_fraction``).
    The source second-extreme stop, profit exit and hour-14 exit cancel open orders and
    close reduce-only through a persistent latch until the account is actually flat with
    nothing pending. An open position while the channel is unavailable (restart without
    enough history) cannot evaluate its stop and is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    unprotected-position close.
    """

    def __init__(self, config: FiveDayHighLowBreakoutPriceChannelConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.channel = DailyChannel(config.lookback_days)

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
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        levels = self.channel.update(
            bar_time,
            bar.high.as_double(),
            bar.low.as_double(),
        )
        if not allow_orders:
            return
        close = bar.close.as_double()
        position_side = self._position_side()
        if self._exit_pending or position_side is not None:
            exit_now = (
                self._exit_pending
                or levels is None
                or source_should_exit(
                    position_side,
                    close,
                    levels,
                    entry_factor_pct=float(self.config.entry_factor_pct),
                    profit_target_pct=float(self.config.profit_target_pct),
                    hour=bar_time.hour,
                )
            )
            if not exit_now or self._latch_exit(position_side is not None):
                return
        if levels is None or self._has_pending_orders():
            return
        signal = source_entry_signal(
            close,
            levels,
            entry_factor_pct=float(self.config.entry_factor_pct),
            profit_target_pct=float(self.config.profit_target_pct),
            hour=bar_time.hour,
        )
        if signal is None:
            return
        self._submit_entry(signal, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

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

    def _submit_entry(self, signal: EntrySignal, price: float) -> None:
        """Submit the already-triggered Pine stop entry as a market order."""
        quantity = self._qty(price)
        if quantity is None:
            return
        side = OrderSide.BUY if signal.side == "BUY" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.channel.reset()
        self._exit_pending = False
