from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "renko-emulation-trend-reversal-flip"

@dataclass
class RenkoSnapshot:
    renko_price: float
    brick_dir: int


def renko_reversal_signals(
    history: list[RenkoSnapshot],
    *,
    verify_offset: int,
) -> tuple[bool, bool]:
    """Return long/short reversal edges from Pine multi-step brick comparison."""

    need = verify_offset * 3 + 1
    if len(history) < need:
        return False, False
    cur = history[-1]
    d3 = history[-1 - verify_offset].brick_dir
    d_cur = cur.brick_dir
    p0 = cur.renko_price
    p3 = history[-1 - verify_offset].renko_price
    p6 = history[-1 - 2 * verify_offset].renko_price
    p9 = history[-1 - 3 * verify_offset].renko_price
    long_sig = d3 < d_cur and p3 < p6 and p0 < p3 and p6 < p9
    short_sig = d3 > d_cur and p3 > p6 and p0 > p3 and p6 > p9
    return long_sig, short_sig


class RenkoEmulationTrendReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    brick_size_pct: PositiveFloat = 0.003
    verify_offset: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RenkoEmulationTrendReversalFlip(Strategy):
    """Non-repainting Renko emulation trend reversal long-short flip.

    FMZ index 4115 (Multi-Step-Non-Repainting-Renko-Emulation-Trend-Reversal-Quantitative-Trading-Strategy.md).
    Simulates fixed-size Renko bricks on confirmed bars; long when multi-step
    price/dir checks pass on a new up-brick, short on new down-brick. Pine
  ``brickSize`` literal 3.0 points → ``brick_size_pct`` for crypto perps.
    Chart TF not set in source backtest header — ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. A flip closes the open position reduce-only first;
    the new side is deferred to ``on_position_closed`` and opens only once flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, flat/pending-guarded
    flip, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RenkoEmulationTrendReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._renko_price: float | None = None
        self._brick_dir = 0
        self._history: deque[RenkoSnapshot] = deque(maxlen=64)
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self._exit_pending = False
        self._stopping = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar=bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._pending_entry_side = None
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
        if signals is None or self._has_pending():
            return

        long_sig, short_sig, close_long, close_short = signals
        close = bar.close.as_double()
        closing = False

        if close_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short, closing = False, True
        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long, closing = False, True

        if long_sig and not is_long:
            self._set_position(OrderSide.BUY, close, opposite_open=is_short, closing=closing)
        elif short_sig and not is_short:
            self._set_position(OrderSide.SELL, close, opposite_open=is_long, closing=closing)

    def _set_position(
        self, side: OrderSide, price: float, *, opposite_open: bool, closing: bool,
    ) -> None:
        """Close any opposite position first; open only once flat (see on_position_closed)."""
        if opposite_open or closing:
            self._pending_entry_side = side
            self._pending_entry_price = price
            if opposite_open and not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _advance(
        self,
        *,
        bar: Bar,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        new_brick = False
        if self._renko_price is None:
            self._renko_price = close
            self._append_snapshot()
            return None

        brick_size = close * float(self.config.brick_size_pct)
        if brick_size <= 0.0:
            return None

        diff = close - self._renko_price
        if abs(diff) >= brick_size:
            num_bricks = int(abs(diff) // brick_size)
            if num_bricks < 1:
                num_bricks = 1
            sign = 1 if diff > 0 else -1
            self._renko_price += num_bricks * brick_size * sign
            self._brick_dir = sign
            new_brick = True
            self._append_snapshot()

        if not new_brick:
            self._append_snapshot()
            if not trade:
                return None
            return False, False, False, False

        long_sig, short_sig = renko_reversal_signals(
            list(self._history),
            verify_offset=int(self.config.verify_offset),
        )
        d3 = (
            self._history[-1 - int(self.config.verify_offset)].brick_dir
            if len(self._history) > int(self.config.verify_offset)
            else 0
        )
        close_long = new_brick and d3 < self._brick_dir
        close_short = new_brick and d3 > self._brick_dir
        if not trade:
            return None
        return long_sig, short_sig, close_long, close_short

    def _append_snapshot(self) -> None:
        assert self._renko_price is not None
        self._history.append(RenkoSnapshot(self._renko_price, self._brick_dir))

    def on_position_closed(self, event) -> None:
        """Submit a deferred reversal only after the prior position is flat."""
        if self._stopping or self._pending_entry_side is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        self._pending_entry_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._pending_entry_price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._stopping = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._renko_price = None
        self._brick_dir = 0
        self._history.clear()
        self._pending_entry_side = None
        self._exit_pending = False
        self._stopping = False
