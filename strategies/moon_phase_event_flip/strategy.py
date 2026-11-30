from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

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


STRATEGY_SLUG = "moon-phase-event-flip"


def _normalize(value: float) -> float:
    x = value - math.floor(value)
    if x < 0.0:
        x += 1.0
    return x


def moon_age_from_ts(ts_ns: int) -> float:
    """Return lunar age in days from bar timestamp (UTC calendar date)."""
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    year = dt.year
    month = dt.month
    day = dt.day
    y = year - int((12 - month) / 10)
    m = month + 9
    if m >= 12:
        m -= 12
    k1 = int(365.25 * (y + 4712))
    k2 = int(30.6 * m + 0.5)
    k3 = int(int(y / 100 + 49) * 0.75) - 38
    jd = k1 + k2 + day + 59
    if jd > 2299160:
        jd -= k3
    ip = _normalize((jd - 2451550.1) / 29.530588853)
    return ip * 29.53


def moon_event(prev_age: float | None, age: float) -> int | None:
    """Pine moon flag: 1 on floor wrap, -1 on crossing age 15."""
    if prev_age is None:
        return None
    prev_floor = int(math.floor(prev_age))
    curr_floor = int(math.floor(age))
    if prev_floor > curr_floor:
        return 1
    if prev_floor < 15 <= curr_floor:
        return -1
    return None


class MoonPhaseEventFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sell_on_new_moon: bool = False
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MoonPhaseEventFlip(Strategy):
    """Moon-phase transition flip (new/full moon events).

    FMZ index 3462 (Bidirectional-Trading-Strategy-Based-on-Moon-Phases.md).
    Executable Pine ``calcPhase`` derives lunar age from the bar calendar date;
    ``moon== -1`` on age-15 cross, ``moon==1`` on floor wrap. Default mode buys
    on ``moon==-1`` and sells on ``moon==1`` with same-bar close then entry.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Phase math uses UTC bar
    time. Plot colors and background fills are omitted.
    Changelog 2026-08-14: flip closes run before pending gate; entries gated only.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 0.3
    account-balance notional fraction). An opposite event closes reduce-only first and
    opens the new side only in ``on_position_closed`` once flat with nothing pending. The
    source has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MoonPhaseEventFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_age: float | None = None
        self._was_in_long = False
        self._was_in_short = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return

        buy_signal, sell_signal = signals
        close = bar.close.as_double()
        if buy_signal:
            self._apply(OrderSide.BUY, close, same=is_long, opposite=is_short,
                        allowed=bool(self.config.allow_long))
        elif sell_signal:
            self._apply(OrderSide.SELL, close, same=is_short, opposite=is_long,
                        allowed=bool(self.config.allow_short))

    def _apply(self, side: OrderSide, price: float, *, same: bool, opposite: bool,
               allowed: bool) -> None:
        """Close an opposite position (flip when this side is allowed) or enter when flat."""
        if opposite:
            if allowed:
                self._flip(side, price)
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if allowed and not same and not self._has_pending():
            self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        age = moon_age_from_ts(bar.ts_event)
        event = moon_event(self._prev_age, age)
        self._prev_age = age
        if event is None or not trade:
            return None

        if self.config.sell_on_new_moon:
            long_cond = event == 1
            short_cond = event == -1
        else:
            long_cond = event == -1
            short_cond = event == 1

        buy_signal = long_cond and not self._was_in_long
        sell_signal = short_cond and not self._was_in_short

        self._was_in_long = (long_cond or self._was_in_long) and not short_cond
        self._was_in_short = (short_cond or self._was_in_short) and not long_cond

        return buy_signal, sell_signal

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_age = None
        self._was_in_long = False
        self._was_in_short = False
        self._exit_pending = False
        self._deferred_entry = None
