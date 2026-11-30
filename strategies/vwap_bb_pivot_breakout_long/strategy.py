from __future__ import annotations

from collections import deque
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from math import sqrt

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


def _bar_utc_date(bar: Bar) -> date:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


def _hlc3(bar: Bar) -> float:
    return (
        bar.high.as_double() + bar.low.as_double() + bar.close.as_double()
    ) / 3.0


class _WeeklyPivot:
    """Classic pivot point from the prior completed UTC week."""

    def __init__(self) -> None:
        self._week: tuple[int, int] | None = None
        self._high_cur = 0.0
        self._phigh = 0.0
        self._low_cur = 0.0
        self._plow = 0.0
        self._pclose = 0.0
        self._prev_close = 0.0

    def update(self, ts_event: int, high: float, low: float, close: float) -> float | None:
        week = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).isocalendar()
        week_key = (week.year, week.week)
        is_new = self._week is not None and week_key != self._week
        if self._week is None:
            self._week = week_key
            self._high_cur = high
            self._low_cur = low
            self._prev_close = close
            return None
        if is_new:
            self._phigh = self._high_cur
            self._plow = self._low_cur
            self._pclose = self._prev_close
            self._week = week_key
            self._high_cur = high
            self._low_cur = low
        else:
            self._high_cur = max(self._high_cur, high)
            self._low_cur = min(self._low_cur, low)
        self._prev_close = close
        if self._phigh <= 0.0 and self._plow <= 0.0:
            return None
        return (self._phigh + self._plow + self._pclose) / 3.0

    def reset(self) -> None:
        self._week = None
        self._high_cur = 0.0
        self._phigh = 0.0
        self._low_cur = 0.0
        self._plow = 0.0
        self._pclose = 0.0
        self._prev_close = 0.0


STRATEGY_SLUG = "vwap-bb-pivot-breakout-long"


class VwapBbPivotBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 50
    bb_std: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapBbPivotBreakoutLong(Strategy):
    """Session VWAP Bollinger breakout long filtered by weekly pivot support.

    FMZ index 3325 (基于布林带及VWAP的多头突破策略Bollinger-Band-Breakout-Strategy-
    Based-on-VWAP.md). Entry on ``crossover(vwap, basis)`` when ``close >= vPP``;
    partial exit (one third) on profitable ``crossunder(vwap, upper)``; full exit on
    ``crossunder(vwap, lower)``. Pine stop uses ``crossunder(close, close*(1-sl))`` which
    is unreachable — ported literally (no stop fills). Session ``vwap(hlc3)`` resets at
    UTC day boundary on hourly bars. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the port's percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). Because the Pine stop
    is unreachable, ``stop_loss_pct`` also drives an effective loss exit: a completed bar low
    at or below the actual average entry x (1 - pct / 100) cancels open orders and latches
    reduce-only closes until flat with nothing pending. Partial exits stay reduce-only and
    use the actual position quantity.
    """

    def __init__(self, config: VwapBbPivotBreakoutLongConfig) -> None:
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
        self._pivot = _WeeklyPivot()
        self._session_date: date | None = None
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._vwap = 0.0
        self._vwaps: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_vwap: float | None = None
        self._prev_basis: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_close: float | None = None
        self._prev_stop_level: float | None = None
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
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar, is_long=True)):
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        entry, partial_exit, full_exit, stop_exit = signals
        if is_long:
            avg_entry = self._entry_price() or close
            if full_exit or stop_exit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if partial_exit and close > avg_entry:
                self._reduce_one_third()
                return
        if not is_long and entry:
            self._enter(close)

    def _session_vwap(self, bar: Bar) -> float:
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            self._session_date = bar_date
            self._cum_pv = 0.0
            self._cum_vol = 0.0
        src = _hlc3(bar)
        vol = bar.volume.as_double()
        self._cum_pv += src * vol
        self._cum_vol += vol
        self._vwap = self._cum_pv / self._cum_vol if self._cum_vol > 0.0 else src
        return self._vwap

    def _bb_on_vwap(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._vwaps) < length:
            return None
        window = list(self._vwaps)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = float(self.config.bb_std) * sqrt(var)
        return basis, basis + dev, basis - dev

    @staticmethod
    def _crosses_above(prev_a: float, prev_b: float, a: float, b: float) -> bool:
        return prev_a <= prev_b and a > b

    @staticmethod
    def _crosses_below(prev_a: float, prev_b: float, a: float, b: float) -> bool:
        return prev_a >= prev_b and a < b

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        vwap = self._session_vwap(bar)
        self._vwaps.append(vwap)
        pivot = self._pivot.update(
            bar.ts_event,
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        bands = self._bb_on_vwap()
        entry = partial_exit = full_exit = stop_exit = False
        if (
            trade
            and bands is not None
            and pivot is not None
            and self._prev_vwap is not None
            and self._prev_basis is not None
            and self._prev_upper is not None
            and self._prev_lower is not None
            and self._prev_close is not None
        ):
            basis, upper, lower = bands
            entry = (
                self._crosses_above(self._prev_vwap, self._prev_basis, vwap, basis)
                and close >= pivot
            )
            partial_exit = self._crosses_below(self._prev_vwap, self._prev_upper, vwap, upper)
            full_exit = self._crosses_below(self._prev_vwap, self._prev_lower, vwap, lower)
            stop_level = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if self._prev_stop_level is not None:
                stop_exit = self._crosses_below(
                    self._prev_close,
                    self._prev_stop_level,
                    close,
                    stop_level,
                )
        if bands is not None:
            basis, upper, lower = bands
            self._prev_vwap = vwap
            self._prev_basis = basis
            self._prev_upper = upper
            self._prev_lower = lower
            self._prev_close = close
            self._prev_stop_level = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        if bands is None or pivot is None:
            return None
        if not trade:
            return None
        return entry, partial_exit, full_exit, stop_exit

    def _reduce_one_third(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        raw = float(pos.quantity) / 3.0
        assert self.instrument is not None
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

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

        Returns True while the exit is still in progress; no entry on this path.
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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivot.reset()
        self._session_date = None
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._vwap = 0.0
        self._vwaps.clear()
        self._prev_vwap = None
        self._prev_basis = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_close = None
        self._prev_stop_level = None
        self._exit_pending = False
        self._deferred_entry = None
