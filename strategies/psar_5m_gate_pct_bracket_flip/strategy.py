from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "psar-5m-gate-pct-bracket-flip"
_FIVE_MINUTE_NS = 300_000_000_000

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows[-2:])
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs[-2:])
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) > 2:
            self._highs.pop(0)
            self._lows.pop(0)
            self._closes.pop(0)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


class Psar5mGatePctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    filter_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    filter_sar_start: PositiveFloat = 0.02
    filter_sar_increment: PositiveFloat = 0.02
    filter_sar_maximum: PositiveFloat = 0.2
    long_preceding_gain_pct: PositiveFloat = 0.1
    short_preceding_drop_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 0.5
    long_take_profit_pct: PositiveFloat = 0.2
    short_take_profit_pct: PositiveFloat = 0.1
    hard_stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class Psar5mGatePctBracketFlip(Strategy):
    """PSAR cross entries with 5m SAR filter and percent TP/SL.

    FMZ index 4612 (Parabolic-SAR-Trend-Tracking-Strategy-60.md). Executable Pine runs on
    ``period: 1m`` with ``request.security(..., "5", ta.sar(...)[1])`` (5-minute filter,
    not the narrative 1h). Long on close/SAR crossover when bar gain exceeds 0.1% and
    close above prior 5m SAR; short symmetric with 2% drop filter. The filter is the
    prior SAR of the latest 5-minute bar whose close is at or before the 1-minute close.
    A 1-minute bar that closes on a 5-minute boundary waits until that 5-minute bar is
    applied, so the two callback orders select the same snapshot. If a later 1-minute
    bar arrives first, the waiting entry uses the previous snapshot. Exit thresholds use
    Pine's raw ratio inputs (``lose_pct=0.5`` → 50% adverse move, ``win_pct_long=0.2``
    → 20% profit) without an extra ``/100``. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL`` plus ``5-MINUTE-LAST-EXTERNAL`` filter feed. Distinct
    from ``mtf_daily_psar_confirm_flip`` (daily confirm, no pct bracket).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The source 50% ratio stop is effectively inert on 1-minute bars, so the
    added ``hard_stop_loss_pct`` loss exit (not in the source) closes when a completed bar
    breaches the percentage from the actual average entry price. Every exit cancels open
    orders and latches reduce-only closes until flat with nothing pending. After a restart
    the source exit reference is rebuilt from the position ``avg_px_open``; a net position
    without a strategy position record is latch-closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    hard_stop_loss_pct loss exit, exit latch and restart rebuild.
    Changelog 2026-11-02: choose the 5m filter SAR by the 1m close time.
    """

    def __init__(self, config: Psar5mGatePctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.hard_stop_loss_pct < 100:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_pct < 0.001:
            raise ValueError("stop_loss_pct must be at least 0.001")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.filter_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.filter_bar_spec}",
        )
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._filter_sar = _ParabolicSar(
            float(config.filter_sar_start),
            float(config.filter_sar_increment),
            float(config.filter_sar_maximum),
        )
        self._prev_sar: float | None = None
        self._prev_close: float | None = None
        self._filter_sar_prev: float | None = None
        self._filter_marks: dict[int, float] = {}
        self._filter_applied: set[int] = set()
        self._pending_aligned_entry: tuple[Bar, bool, bool] | None = None
        self._last_signal_ts: int | None = None
        self._entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.filter_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.filter_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.filter_bar_type:
                self._advance_filter(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.filter_bar_type:
            self._advance_filter(bar)
            self._settle_pending_entry()
            return
        if bar.bar_type != self.signal_bar_type:
            return
        # Finish a boundary bar that never received its 5m close before moving on.
        released_pending = (
            getattr(self, "_pending_aligned_entry", None) is not None
            and self._moved_past_pending(bar)
        )
        if released_pending:
            self._settle_pending_entry(force=True)
        if self._note_signal_time(bar):
            return
        if not released_pending:
            # A deferred flip entry belongs to the bar that produced it only.
            self._deferred_entry = None
        long_sig, short_sig = self._advance_signal(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending
        if in_position and not exit_now:
            exit_now = self._hard_stop_hit(
                bar.high.as_double(), bar.low.as_double(), is_long=is_long,
            ) or self._source_exit(bar, long_sig, short_sig, is_long=is_long)
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if self._awaiting_aligned_filter(bar):
            self._pending_aligned_entry = (bar, long_sig, short_sig)
            return
        self._evaluate_entry(
            bar, long_sig, short_sig, is_long=is_long, is_short=is_short, in_position=in_position,
        )

    def _open_or_defer(self, side: OrderSide, price: float, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._entry_price = None
        if self._deferred_entry is None:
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
        self._entry_price = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _hard_stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._average_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.hard_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_filter(self, bar: Bar) -> None:
        mark_ts = getattr(bar, "ts_event", None)
        if mark_ts is not None:
            mark_ts = int(mark_ts)
            applied = self._filter_applied
            if mark_ts in applied or (applied and mark_ts < max(applied)):
                return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_sar = self._filter_sar.value
        self._filter_sar.update(high, low, close)
        if mark_ts is not None:
            self._filter_applied.add(mark_ts)
            if len(self._filter_applied) > 16:
                stale = sorted(self._filter_applied)
                for ts in stale[:-2]:
                    self._filter_applied.discard(ts)
                    self._filter_marks.pop(ts, None)
        if prev_sar is None:
            return
        self._filter_sar_prev = prev_sar
        if mark_ts is not None:
            self._filter_marks[mark_ts] = prev_sar

    def _note_signal_time(self, bar: Bar) -> bool:
        """Return True when this 1m close was already applied."""
        ts = getattr(bar, "ts_event", None)
        if ts is None:
            return False
        ts = int(ts)
        last = getattr(self, "_last_signal_ts", None)
        if last is not None and ts <= last:
            return True
        self._last_signal_ts = ts
        return False

    def _moved_past_pending(self, bar: Bar) -> bool:
        pending = self._pending_aligned_entry
        if pending is None:
            return False
        ts = getattr(bar, "ts_event", None)
        if ts is None:
            return True
        return int(ts) > int(pending[0].ts_event)

    def _awaiting_aligned_filter(self, bar: Bar) -> bool:
        """A 5m boundary close needs the snapshot written by that same 5m bar."""
        ts = getattr(bar, "ts_event", None)
        if ts is None:
            return False
        ts = int(ts)
        if ts % _FIVE_MINUTE_NS != 0:
            return False
        marks = getattr(self, "_filter_marks", None) or {}
        applied = getattr(self, "_filter_applied", None)
        if ts in marks or (applied is not None and ts in applied):
            return False
        if marks or applied:
            return True
        filter_sar = getattr(self, "_filter_sar", None)
        return filter_sar is not None and filter_sar.value is not None

    def _filter_as_of(self, bar: Bar) -> float | None:
        ts = getattr(bar, "ts_event", None)
        marks = getattr(self, "_filter_marks", None)
        if ts is None or not marks:
            return self._filter_sar_prev
        ts = int(ts)
        chosen_ts: int | None = None
        chosen: float | None = None
        for mark_ts, value in marks.items():
            if mark_ts <= ts and (chosen_ts is None or mark_ts > chosen_ts):
                chosen_ts = mark_ts
                chosen = value
        return chosen

    def _settle_pending_entry(self, *, force: bool = False) -> None:
        pending = getattr(self, "_pending_aligned_entry", None)
        if pending is None:
            return
        bar, long_sig, short_sig = pending
        ts = int(bar.ts_event)
        marks = getattr(self, "_filter_marks", {})
        moved_past = bool(marks) and max(marks) > ts
        if not force and ts not in marks and not moved_past:
            return
        self._pending_aligned_entry = None
        if self._exit_pending or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        self._evaluate_entry(
            bar, long_sig, short_sig,
            is_long=is_long, is_short=is_short, in_position=is_long or is_short,
        )

    def _evaluate_entry(
        self, bar: Bar, long_sig: bool, short_sig: bool, *,
        is_long: bool, is_short: bool, in_position: bool,
    ) -> None:
        if self._has_pending():
            return
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        filter_sar = self._filter_as_of(bar)
        if filter_sar is None or self._prev_sar is None:
            return
        long_ok = (
            long_sig
            and open_px > 0.0
            and (close - open_px) / open_px > float(self.config.long_preceding_gain_pct) / 100.0
            and close > filter_sar
        )
        short_ok = (
            short_sig
            and open_px > 0.0
            and (open_px - close) / open_px > float(self.config.short_preceding_drop_pct) / 100.0
            and close < filter_sar
        )
        if long_ok and not is_long:
            self._open_or_defer(OrderSide.BUY, close, in_position)
        elif short_ok and not is_short:
            self._open_or_defer(OrderSide.SELL, close, in_position)

    def _advance_signal(self, bar: Bar, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        sar = self._sar.update(high, low, close)
        long_sig = False
        short_sig = False
        if sar is not None and self._prev_sar is not None and self._prev_close is not None:
            long_sig = _crossed_over(self._prev_close, self._prev_sar, close, sar)
            short_sig = _crossed_under(self._prev_close, self._prev_sar, close, sar)
        if sar is not None:
            self._prev_sar = sar
        self._prev_close = close
        if not trade:
            return False, False
        return long_sig, short_sig

    def _source_exit(self, bar: Bar, long_sig: bool, short_sig: bool, *, is_long: bool) -> bool:
        """Source take-profit-on-opposite-cross and raw-ratio stop against the entry close."""
        close = bar.close.as_double()
        entry = self._entry_price
        if entry is None or entry <= 0.0:
            # Restart without a recorded entry: rebuild the reference from the actual fill.
            entry = self._average_entry()
            self._entry_price = entry
        if entry is None:
            return False
        if is_long:
            pnl_pct = (close - entry) / entry
            return (
                short_sig and pnl_pct > float(self.config.long_take_profit_pct)
            ) or (entry - close) / entry > float(self.config.stop_loss_pct)
        pnl_pct = (entry - close) / entry
        return (
            long_sig and pnl_pct > float(self.config.short_take_profit_pct)
        ) or (close - entry) / entry > float(self.config.stop_loss_pct)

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
        self._entry_price = price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._pending_aligned_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.filter_bar_type)

    def on_reset(self) -> None:
        self._sar.reset()
        self._filter_sar.reset()
        self._prev_sar = None
        self._prev_close = None
        self._filter_sar_prev = None
        self._filter_marks.clear()
        self._filter_applied.clear()
        self._pending_aligned_entry = None
        self._last_signal_ts = None
        self._entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
