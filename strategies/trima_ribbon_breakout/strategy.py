from __future__ import annotations

from collections import deque
from datetime import timedelta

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

STRATEGY_SLUG = "trima-ribbon-breakout"

_MA_LENGTHS = (5, 8, 13, 20, 30, 45, 70, 105, 150, 200)


class _Trima:
    """Pine trima: SMA(SMA(src, len), len)."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._inner: deque[float] = deque(maxlen=length)
        self._outer: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._inner.append(value)
        if len(self._inner) < self.length:
            return None
        inner_sma = sum(self._inner) / self.length
        self._outer.append(inner_sma)
        if len(self._outer) < self.length:
            return None
        return sum(self._outer) / self.length

    def reset(self) -> None:
        self._inner.clear()
        self._outer.clear()


class TrimaRibbonBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    confirm_bars: PositiveInt = 3
    above_count: PositiveInt = 8
    close_count: PositiveInt = 6
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TrimaRibbonBreakout(Strategy):
    """TRIMA ribbon breakout with multi-bar confirmation and MA200 filter.

    FMZ index 3255 — 基于多个移动平均带策略Moving-Average-Ribbon-Strategy.md.
    Pine has no backtest period comment; runs on 1-hour bars here. Plot colors
    omitted. Same-bar order matches Pine: ``strategy.entry`` before ``strategy.close``.
    Changelog 2026-08-14: reorder same-bar entry before close exits.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source has no loss exit; the added ``stop_loss_pct`` (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry (``avg_px_open``), then latches (cancel orders, keep closing) until flat with
    nothing pending; a position without a strategy record is closed the same way. A
    reversal closes first and opens the new side only after ``on_position_closed``
    proves the account flat; when the same bar also meets the new side's close rule
    (the source would enter and immediately close), the reversal only closes.
    """

    def __init__(self, config: TrimaRibbonBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._mas = {length: _Trima(length) for length in _MA_LENGTHS}
        self._history: deque[dict[str, float]] = deque(maxlen=210)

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        ready = self._update(bar)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not ready or self._has_pending():
            return

        close = bar.close.as_double()
        long_entry = (
            self._above_confirmed(self.config.confirm_bars, "ma200")
            and all(self._above_most(self.config.above_count, offset) for offset in (1, 2, 3))
        )
        short_entry = (
            self._below_confirmed(self.config.confirm_bars, "ma200")
            and all(self._below_most(self.config.above_count, offset) for offset in (1, 2, 3))
        )
        close_long = all(
            self._below_most(self.config.close_count, offset)
            for offset in (1, 2, 3)
        )
        close_short = all(
            self._above_most(self.config.close_count, offset)
            for offset in (1, 2, 3)
        )

        # Pine order: strategy.entry before strategy.close.
        if long_entry:
            if is_long:
                pass
            elif is_short:
                if close_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                else:
                    self._stage(OrderSide.BUY, close, opposite_open=True)
                is_short = False
            elif self._enter(OrderSide.BUY, close):
                is_long = True
        elif short_entry:
            if is_short:
                pass
            elif is_long:
                if close_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                else:
                    self._stage(OrderSide.SELL, close, opposite_open=True)
                is_long = False
            elif self._enter(OrderSide.SELL, close):
                is_short = True

        if is_long and close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if is_short and close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(self, bar: Bar) -> bool:
        close = bar.close.as_double()
        values: dict[str, float] = {}
        for length, trima in self._mas.items():
            ma = trima.update(close)
            if ma is None:
                return False
            values[f"ma{length}"] = ma
        values["close"] = close
        self._history.append(values)
        return len(self._history) >= 204

    def _row(self, offset: int) -> dict[str, float] | None:
        if offset >= len(self._history):
            return None
        return self._history[-1 - offset]

    def _above_most(self, threshold: int, offset: int) -> bool:
        row = self._row(offset)
        if row is None:
            return False
        close = row["close"]
        count = sum(1 for length in _MA_LENGTHS if close > row[f"ma{length}"])
        return count >= threshold

    def _below_most(self, threshold: int, offset: int) -> bool:
        row = self._row(offset)
        if row is None:
            return False
        close = row["close"]
        count = sum(1 for length in _MA_LENGTHS if close < row[f"ma{length}"])
        return count >= threshold

    def _above_confirmed(self, bars: int, ref_key: str) -> bool:
        for offset in range(1, bars + 1):
            row = self._row(offset)
            if row is None:
                return False
            close = row["close"]
            ma_ref = row[ref_key]
            ma05 = row["ma5"]
            ma105 = row["ma105"]
            ma200 = row["ma200"]
            if (
                close < ma_ref
                and not (close > ma200 * 1.01)
                and not (ma05 > ma105 * 1.015)
            ):
                return False
        return True

    def _below_confirmed(self, bars: int, ref_key: str) -> bool:
        for offset in range(1, bars + 1):
            row = self._row(offset)
            if row is None:
                return False
            close = row["close"]
            ma_ref = row[ref_key]
            ma05 = row["ma5"]
            ma105 = row["ma105"]
            if (
                close > ma_ref
                and not (close < ma_ref * 0.99)
                and not (ma05 < ma105 * 0.985)
            ):
                return False
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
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

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for trima in self._mas.values():
            trima.reset()
        self._history.clear()
        self._exit_pending = False
        self._deferred_entry = None
