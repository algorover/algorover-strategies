from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema5-8-13-golden-cross-asymmetric-flip"


class Ema5813GoldenCrossAsymmetricFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 5
    mid_ema_length: PositiveInt = 8
    slow_ema_length: PositiveInt = 13
    long_only: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema5813GoldenCrossAsymmetricFlip(Strategy):
    """EMA 5/8/13 dual-crossover long with asymmetric short, separate closes.

    FMZ index 4584 (快慢EMA黄金交叉突破策略Fast-and-Slow-EMA-Golden-Cross-Breakthrough-Strategy.md).
    Executable Pine v4: long when ``crossover(ema5, ema8) and crossover(ema5, ema13)``
    on the same bar; short when ``(ema5 < ema8 and crossunder(ema5, ema13)) or
    (ema5 < ema13 and crossunder(ema5, ema8))``. Long closes on
    ``crossunder(ema5, ema13) or crossunder(close, ema13)``; short closes on
    ``crossover(ema5, ema13)``. RSI(14) and DMI are computed in source but not
    wired into ``strategy.entry``/``close`` (ADX filter is commented out).
    ``long_only`` maps Pine ``longOnly`` (default false). Source ``period: 2h``
    → ``2-HOUR-LAST-EXTERNAL``. Managed ``order_fraction`` replaces percent-of-equity.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A flip (or a signal close followed by a same-bar entry)
    closes reduce-only first and defers the new entry until ``on_position_closed`` proves
    the account flat with no pending orders. A long entry and long close on the same bar
    net to flat (as the source's sequential entry-then-close did). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema5813GoldenCrossAsymmetricFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.mid_ema_length:
            raise ValueError("fast_ema_length must be less than mid_ema_length")
        if config.mid_ema_length >= config.slow_ema_length:
            raise ValueError("mid_ema_length must be less than slow_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._mid = ExponentialMovingAverage(int(config.mid_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._prev_fast: float | None = None
        self._prev_mid: float | None = None
        self._prev_slow: float | None = None
        self._prev_close: float | None = None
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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, exit_long, exit_short = signals

        closing = False
        if (is_long and exit_long) or (is_short and exit_short):
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
        if long_entry and exit_long:
            # Source enters long then closes it on the same bar: the net result is flat.
            if in_position and not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_entry:
            side = OrderSide.BUY
        elif short_entry and not self.config.long_only:
            side = OrderSide.SELL
        else:
            return
        if not closing and ((side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)):
            return
        if in_position:
            # Close first (if not already closing); open only once actually flat.
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        prev_fast, prev_mid, prev_slow, prev_close = (
            self._prev_fast,
            self._prev_mid,
            self._prev_slow,
            self._prev_close,
        )
        self._fast.update_raw(close)
        self._mid.update_raw(close)
        self._slow.update_raw(close)
        if not (self._fast.initialized and self._mid.initialized and self._slow.initialized):
            self._prev_close = close
            return None
        fast = float(self._fast.value)
        mid = float(self._mid.value)
        slow = float(self._slow.value)
        self._prev_fast = fast
        self._prev_mid = mid
        self._prev_slow = slow
        self._prev_close = close
        if not trade or prev_fast is None or prev_mid is None or prev_slow is None or prev_close is None:
            return False, False, False, False
        long_entry = _crossed_over(prev_fast, prev_mid, fast, mid) and _crossed_over(
            prev_fast, prev_slow, fast, slow
        )
        short_entry = (fast < mid and _crossed_under(prev_fast, prev_slow, fast, slow)) or (
            fast < slow and _crossed_under(prev_fast, prev_mid, fast, mid)
        )
        exit_long = _crossed_under(prev_fast, prev_slow, fast, slow) or _crossed_under(
            prev_close, prev_slow, close, slow
        )
        exit_short = _crossed_over(prev_fast, prev_slow, fast, slow)
        return long_entry, short_entry, exit_long, exit_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._fast.reset()
        self._mid.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_mid = None
        self._prev_slow = None
        self._prev_close = None
