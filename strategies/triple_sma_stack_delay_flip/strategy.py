from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-sma-stack-delay-flip"


class TripleSmaStackDelayFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 60
    mid_length: PositiveInt = 150
    slow_length: PositiveInt = 600
    long_delay_bars: PositiveInt = 15
    short_delay_bars: PositiveInt = 15
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TripleSmaStackDelayFlip(Strategy):
    """Triple SMA bullish/bearish stack with delayed entry and exit.

    FMZ index 5081 (Simple-Moving-Average-Crossover-Strategy.md). Long when fast
    > mid > slow has held for ``long_delay_bars`` after the stack first formed;
    short on the inverse stack with ``short_delay_bars``.     Opposite delayed stack closes the open leg (Pine swaps
    ``close_short``→LongPosition, ``close_long``→ShortPosition). Source ``period: 3h`` remapped to ``1-HOUR-LAST-EXTERNAL``
    (Binance has no 3h); lengths and delay bars scaled 3× (20/50/200/5 → 60/150/600/15).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: TripleSmaStackDelayFlipConfig) -> None:
        super().__init__(config)
        if not config.fast_length < config.mid_length < config.slow_length:
            raise ValueError("SMA lengths must satisfy fast < mid < slow")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._mid = SimpleMovingAverage(int(config.mid_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        max_delay = max(int(config.long_delay_bars), int(config.short_delay_bars))
        self._long_stack_hist: deque[bool] = deque(maxlen=max_delay + 2)
        self._short_stack_hist: deque[bool] = deque(maxlen=max_delay + 2)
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        enter_long, enter_short, close_long, close_short = signals
        close = bar.close.as_double()
        closing = False

        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
            closing = True
        if close_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False
            closing = True

        if enter_long and not is_long:
            entry = (OrderSide.BUY, close)
        elif enter_short and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        if in_position:
            # Close the open position first; open only once actually flat.
            self._deferred_entry = entry
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _delayed_stack_entry(self, hist: deque[bool], delay: int) -> bool:
        need = delay + 2
        if len(hist) < need:
            return False
        current = hist[-1]
        at_delay = hist[-(delay + 1)]
        before = hist[-(delay + 2)]
        return current and at_delay and not before

    def _stack_exit_long(self, short_hist: deque[bool], bull_now: bool, delay: int) -> bool:
        """Pine ``close_short`` closes ``LongPosition``."""
        need = delay + 2
        if len(short_hist) < need:
            return False
        return bull_now and not short_hist[-(delay + 2)]

    def _stack_exit_short(self, long_hist: deque[bool], bear_now: bool, delay: int) -> bool:
        """Pine ``close_long`` closes ``ShortPosition``."""
        need = delay + 2
        if len(long_hist) < need:
            return False
        return bear_now and not long_hist[-(delay + 2)]

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._mid.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._mid.initialized or not self._slow.initialized:
            return None

        fast = self._fast.value
        mid = self._mid.value
        slow = self._slow.value
        long_stack = fast > mid > slow
        short_stack = fast < mid < slow
        self._long_stack_hist.append(long_stack)
        self._short_stack_hist.append(short_stack)

        if not trade:
            return None

        long_delay = int(self.config.long_delay_bars)
        short_delay = int(self.config.short_delay_bars)
        enter_long = self._delayed_stack_entry(self._long_stack_hist, long_delay)
        enter_short = self._delayed_stack_entry(self._short_stack_hist, short_delay)
        close_long = self._stack_exit_long(self._short_stack_hist, long_stack, short_delay)
        close_short = self._stack_exit_short(self._long_stack_hist, short_stack, long_delay)
        return enter_long, enter_short, close_long, close_short

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._mid.reset()
        self._slow.reset()
        self._long_stack_hist.clear()
        self._short_stack_hist.clear()
        self._exit_pending = False
        self._deferred_entry = None
