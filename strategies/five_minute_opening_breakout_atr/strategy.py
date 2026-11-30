from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class OpeningBreakoutDecision:
    """Return entries and the protective levels calculated at a bar close."""

    enter_long: bool = False
    enter_short: bool = False
    long_stop: float | None = None
    long_target: float | None = None
    short_stop: float | None = None
    short_target: float | None = None


class FiveMinuteOpeningBreakoutSignal:
    """Evaluate the FMZ opening-range crosses and Wilder ATR on five-minute bars."""

    def __init__(
        self,
        atr_period: int = 14,
        stop_loss_factor: float = 1.0,
        take_profit_factor: float = 1.5,
        session_hour: int = 9,
        session_minute: int = 30,
    ) -> None:
        if atr_period <= 0:
            raise ValueError("atr_period must be positive")
        if stop_loss_factor <= 0 or take_profit_factor <= 0:
            raise ValueError("protective factors must be positive")
        if not 0 <= session_hour <= 23:
            raise ValueError("session_hour must be between 0 and 23")
        if session_minute not in range(0, 60, 5):
            raise ValueError("session_minute must align to a five-minute bar")
        self.atr_period = atr_period
        self.stop_loss_factor = stop_loss_factor
        self.take_profit_factor = take_profit_factor
        self.session_hour = session_hour
        self.session_minute = session_minute
        self._range_day: date | None = None
        self._high_price: float | None = None
        self._low_price: float | None = None
        self._previous_close: float | None = None
        self._previous_high_price: float | None = None
        self._previous_low_price: float | None = None
        self._previous_atr_close: float | None = None
        self._atr: float | None = None
        self._true_ranges: list[float] = []
        self._last_bar_time: datetime | None = None

    @property
    def atr(self) -> float | None:
        """Return the latest Wilder ATR, or None until its seed is complete."""
        return self._atr

    def update(
        self,
        bar_time: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> OpeningBreakoutDecision:
        """Append one completed bar and return its signal and next-bar levels."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if high < max(open_price, low, close) or low > min(open_price, high, close):
            raise ValueError("OHLC prices are inconsistent")
        utc_time = bar_time.astimezone(timezone.utc)
        if self._last_bar_time is not None and utc_time <= self._last_bar_time:
            raise ValueError("bars must be strictly ordered")
        if utc_time.minute % 5 != 0 or utc_time.second != 0 or utc_time.microsecond != 0:
            raise ValueError("bar_time must end on a five-minute boundary")

        interval_start = utc_time - timedelta(minutes=5)
        if (
            interval_start.hour == self.session_hour
            and interval_start.minute == self.session_minute
        ):
            self._range_day = interval_start.date()
            self._high_price = high
            self._low_price = low

        atr = self._update_atr(high, low, close)
        enter_long = self._cross_above(
            close,
            self._high_price,
            self._previous_close,
            self._previous_high_price,
        )
        enter_short = self._cross_below(
            close,
            self._low_price,
            self._previous_close,
            self._previous_low_price,
        )
        range_width = (
            self._high_price - self._low_price
            if self._high_price is not None and self._low_price is not None
            else None
        )
        decision = OpeningBreakoutDecision(
            enter_long=enter_long,
            enter_short=enter_short,
            long_stop=(
                self._low_price - atr * self.stop_loss_factor
                if self._low_price is not None and atr is not None
                else None
            ),
            long_target=(
                self._high_price + range_width * self.take_profit_factor
                if self._high_price is not None and range_width is not None
                else None
            ),
            short_stop=(
                self._high_price + atr * self.stop_loss_factor
                if self._high_price is not None and atr is not None
                else None
            ),
            short_target=(
                self._low_price - range_width * self.take_profit_factor
                if self._low_price is not None and range_width is not None
                else None
            ),
        )
        self._previous_close = close
        self._previous_high_price = self._high_price
        self._previous_low_price = self._low_price
        self._last_bar_time = utc_time
        return decision

    def _update_atr(self, high: float, low: float, close: float) -> float | None:
        """Apply the same true-range seed and Wilder smoothing used by ta.atr."""
        true_range = high - low
        if self._previous_atr_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_atr_close),
                abs(low - self._previous_atr_close),
            )
        self._previous_atr_close = close
        if self._atr is not None:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period
            return self._atr
        self._true_ranges.append(true_range)
        if len(self._true_ranges) == self.atr_period:
            self._atr = sum(self._true_ranges) / self.atr_period
            self._true_ranges.clear()
        return self._atr

    @staticmethod
    def _cross_above(
        current: float,
        level: float | None,
        previous: float | None,
        previous_level: float | None,
    ) -> bool:
        return bool(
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
        return bool(
            level is not None
            and previous is not None
            and previous_level is not None
            and current < level
            and previous >= previous_level
        )

    def reset(self) -> None:
        """Clear the opening range, crossover history, and ATR state."""
        self.__init__(
            atr_period=self.atr_period,
            stop_loss_factor=self.stop_loss_factor,
            take_profit_factor=self.take_profit_factor,
            session_hour=self.session_hour,
            session_minute=self.session_minute,
        )


STRATEGY_SLUG = "five-minute-opening-breakout-atr"


class FiveMinuteOpeningBreakoutAtrStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    stop_loss_factor: PositiveFloat = 1.0
    take_profit_factor: PositiveFloat = 1.5
    session_hour: int = 9
    session_minute: int = 30
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734


class FiveMinuteOpeningBreakoutAtrStrategy(Strategy):
    """Trade five-minute opening-range crosses with dynamic protective levels.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1 HYPE maps to ``order_fraction``). The
    legacy doubled-quantity netting reversal is replaced by a reduce-only close first;
    the opposite entry is sized only from ``on_position_closed`` once flat with nothing
    pending. The source range/ATR stop and target are checked on completed bars as
    before; because those levels move with each day's opening range, an added
    ``stop_loss_pct`` from the actual average entry price also applies. Every exit
    latches (cancel open orders, keep closing reduce-only) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FiveMinuteOpeningBreakoutAtrStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_factor < 0.01:
            raise ValueError("stop_loss_factor must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal = FiveMinuteOpeningBreakoutSignal(
            atr_period=int(config.atr_period),
            stop_loss_factor=float(config.stop_loss_factor),
            take_profit_factor=float(config.take_profit_factor),
            session_hour=int(config.session_hour),
            session_minute=int(config.session_minute),
        )
        self._long_stop: float | None = None
        self._long_target: float | None = None
        self._short_stop: float | None = None
        self._short_target: float | None = None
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        exit_touched = allow_orders and self._protective_exit_touched(bar, is_long, is_short)
        decision = self.signal.update(
            datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc),
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._long_stop = decision.long_stop
        self._long_target = decision.long_target
        self._short_stop = decision.short_stop
        self._short_target = decision.short_target
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit or (in_position and exit_touched):
            if self._latch_exit(in_position):
                return
            # Source semantics: no entry on the bar of a protective exit.
            return
        if self._has_pending_orders():
            return
        side = None
        if decision.enter_long and not is_long:
            side = OrderSide.BUY
        elif decision.enter_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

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

    def _protective_exit_touched(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        """Check levels active during this bar, with stop precedence on ambiguity."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return bool(
                (self._long_stop is not None and low <= self._long_stop)
                or (self._long_target is not None and high >= self._long_target)
            )
        if is_short:
            return bool(
                (self._short_stop is not None and high >= self._short_stop)
                or (self._short_target is not None and low <= self._short_target)
            )
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit a managed-size market entry from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._long_stop = None
        self._long_target = None
        self._short_stop = None
        self._short_target = None
        self._exit_pending = False
        self._deferred_entry = None
