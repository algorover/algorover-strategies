from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-persist-breakout"


class DualEmaPersistBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 10
    ema_mid: PositiveInt = 20
    ema_slow: PositiveInt = 50
    ema_trend: PositiveInt = 200
    persist_bars: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualEmaPersistBreakout(Strategy):
    """Dual EMA alignment breakout after sustained trend confirmation.

    FMZ index 3149 (Dual-Moving-Average-Range-Breakout-Strategy.md). Pine EMA
    10/20/50/200: long when 10>200 and 20>50 sustained ``persist_bars`` bars;
    short when 10<200 and 20<50 likewise. Closes when either pair breaks
    alignment. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    The entry test reads the alignment history at fixed offsets 10 and 11 while the
    history keeps ``persist_bars + 2`` values, so ``persist_bars`` below 8 can never
    enter; the signal logic is kept unchanged.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. Any entry on a bar that also closes a position
    (alignment break or reversal) is deferred until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualEmaPersistBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema10 = ExponentialMovingAverage(int(config.ema_fast))
        self._ema20 = ExponentialMovingAverage(int(config.ema_mid))
        self._ema50 = ExponentialMovingAverage(int(config.ema_slow))
        self._ema200 = ExponentialMovingAverage(int(config.ema_trend))
        history = int(config.persist_bars) + 2
        self._long_hist: deque[bool] = deque(maxlen=history)
        self._short_hist: deque[bool] = deque(maxlen=history)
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        long_entry, short_entry, close_long, close_short = signals
        close = bar.close.as_double()
        closing = False

        if is_long and close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True
        if is_short and close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            closing = True

        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
            opposite_open = is_short
        elif short_entry and not is_short:
            side = OrderSide.SELL
            opposite_open = is_long
        if side is None:
            return
        if opposite_open:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            closing = True
        if closing:
            # Close first; open only once actually flat.
            self._deferred_entry = (side, close)
            return
        self._enter(side, close)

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

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._ema10.update_raw(close)
        self._ema20.update_raw(close)
        self._ema50.update_raw(close)
        self._ema200.update_raw(close)
        if not all(
            ind.initialized
            for ind in (self._ema10, self._ema20, self._ema50, self._ema200)
        ):
            return None

        ema10 = float(self._ema10.value)
        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)
        ema200 = float(self._ema200.value)
        long_aligned = ema10 > ema200 and ema20 > ema50
        short_aligned = ema10 < ema200 and ema20 < ema50

        long_at_10 = self._hist_value(self._long_hist, 10)
        long_at_11 = self._hist_value(self._long_hist, 11)
        short_at_10 = self._hist_value(self._short_hist, 10)
        short_at_11 = self._hist_value(self._short_hist, 11)

        long_entry = long_aligned and long_at_10 and not long_at_11
        short_entry = short_aligned and short_at_10 and not short_at_11
        close_long = ema10 < ema200 or (ema20 < ema50 and not long_at_11)
        close_short = ema10 > ema200 or (ema20 > ema50 and not short_at_11)

        self._long_hist.appendleft(long_aligned)
        self._short_hist.appendleft(short_aligned)
        return long_entry, short_entry, close_long, close_short

    def _hist_value(self, hist: deque[bool], offset: int) -> bool:
        if len(hist) < offset:
            return False
        return hist[offset - 1]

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema10.reset()
        self._ema20.reset()
        self._ema50.reset()
        self._ema200.reset()
        self._long_hist.clear()
        self._short_hist.clear()
        self._exit_pending = False
        self._deferred_entry = None
