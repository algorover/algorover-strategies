from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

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

WeekdayChoice = Literal["long", "short", "none"]


STRATEGY_SLUG = "weekday-custom-direction-flip"


def _pine_dayofweek(dt: datetime) -> int:
    """Pine v4 ``dayofweek``: Sunday=1 … Saturday=7."""
    return (dt.weekday() + 1) % 7 + 1


# Pine ``timeframes`` array order (index → dayofweek value); labels are offset one day.
_PINE_TIMEFRAMES = (7, 1, 2, 3, 4, 5, 6)


def _pine_option_index(dow: int) -> int | None:
    for i, value in enumerate(_PINE_TIMEFRAMES):
        if dow == value:
            return i
    return None


def _weekday_options(
    *,
    sunday: WeekdayChoice,
    monday: WeekdayChoice,
    tuesday: WeekdayChoice,
    wednesday: WeekdayChoice,
    thursday: WeekdayChoice,
    friday: WeekdayChoice,
    saturday: WeekdayChoice,
) -> tuple[WeekdayChoice, ...]:
    return sunday, monday, tuesday, wednesday, thursday, friday, saturday


class WeekdayCustomDirectionFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sunday: WeekdayChoice = "none"
    monday: WeekdayChoice = "long"
    tuesday: WeekdayChoice = "long"
    wednesday: WeekdayChoice = "long"
    thursday: WeekdayChoice = "none"
    friday: WeekdayChoice = "none"
    saturday: WeekdayChoice = "none"
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class WeekdayCustomDirectionFlip(Strategy):
    """Per-weekday long/short/none calendar flip.

    FMZ index 4791 (毎日交易策略Day-of-the-Week-Custom-Trading-Strategy.md).
    On a weekday whose configured direction differs from the prior slot in Pine's
    ``timeframes`` array, close all and optionally enter the new direction. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: review — map ``dayofweek`` via Pine ``timeframes`` array
    ``(7,1,2,3,4,5,6)`` not ``dow-1``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low/high breaches the percentage from the actual average entry, then
    latches (cancel orders, keep closing) until flat with nothing pending; a net position
    without a strategy position record is closed the same way. On a direction change an
    open position is closed first and the new direction opens only once flat with nothing
    pending.
    """

    def __init__(self, config: WeekdayCustomDirectionFlipConfig) -> None:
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
        self.signal_bar_type = config.bar_type
        self._options = _weekday_options(
            sunday=config.sunday,
            monday=config.monday,
            tuesday=config.tuesday,
            wednesday=config.wednesday,
            thursday=config.thursday,
            friday=config.friday,
            saturday=config.saturday,
        )
        self._exit_pending = False
        self._deferred_entry: tuple | None = None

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        action = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if action is None or self._has_pending():
            return

        close = bar.close.as_double()
        close_all, direction = action
        side = None
        if direction == "long":
            side = OrderSide.BUY
        elif direction == "short":
            side = OrderSide.SELL
        if close_all and in_position:
            # Close first; the new direction opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, WeekdayChoice] | None:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        idx = _pine_option_index(_pine_dayofweek(ts))
        if idx is None:
            return None
        today = self._options[idx]
        prev_idx = 6 if idx == 0 else idx - 1
        prev_day = self._options[prev_idx]
        changed = today != prev_day
        if not trade:
            return None
        if not changed:
            return False, "none"
        direction: WeekdayChoice = "none" if today == "none" else today
        return True, direction

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._avg_entry()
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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
