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


STRATEGY_SLUG = "dual-donchian-turtle-trail-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class DualDonchianTurtleTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_dc1: PositiveInt = 20
    period_dc2: PositiveInt = 20
    period_offset: PositiveInt = 20
    period_exit: PositiveInt = 10
    take_profit_pct: PositiveFloat = 20.0
    use_take_profit: bool = False
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualDonchianTurtleTrailFlip(Strategy):
    """Dual Donchian breakout with offset confirmation and trailing exit channel.

    FMZ index 4166 (Multi-Channel-Adaptive-Turtle-Trading-Strategy-with-Dynamic-Stop-
    Loss-System.md).     Fast channel breakout plus slow offset filter; exit channel
    trails ``lower_exit`` / ``upper_exit``. Optional percent take-profit (default off).
    Breakout/cross checks use lagged channel levels per Pine ``upper_fast[1]`` /
    ``upper_slow[1]``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. 3Commas alert block omitted.

    Single position, no pyramiding. Opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. An
    opposite breakout closes reduce-only first; the new entry is deferred to
    ``on_position_closed`` and opens only once flat with no pending orders. Long /
    short state flags are set only after an entry order is actually submitted.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches that percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    flip, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualDonchianTurtleTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        dc1 = int(config.period_dc1)
        dc2 = int(config.period_dc2)
        off = int(config.period_offset)
        ex = int(config.period_exit)
        self._fast_highs: deque[float] = deque(maxlen=dc1 + 1)
        self._fast_lows: deque[float] = deque(maxlen=dc1 + 1)
        self._slow_highs: deque[float] = deque(maxlen=dc2 + off + 1)
        self._slow_lows: deque[float] = deque(maxlen=dc2 + off + 1)
        self._exit_highs: deque[float] = deque(maxlen=ex + 1)
        self._exit_lows: deque[float] = deque(maxlen=ex + 1)
        self._prev_close: float | None = None
        self._prev_upper_fast: float | None = None
        self._prev_lower_fast: float | None = None
        self._prev_upper_slow: float | None = None
        self._prev_lower_slow: float | None = None
        self._offset = off
        self._in_long = False
        self._in_short = False
        self._exit_long_level: float | None = None
        self._exit_short_level: float | None = None
        self._take_profit: float | None = None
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
        if signals is None:
            return
        buy, sell, exit_long, exit_short, tp_long, tp_short = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._reset_long()
            self._reset_short()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        closing = False
        if is_long and (exit_long or tp_long):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_long()
            is_long = False
            closing = True
        elif is_short and (exit_short or tp_short):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_short()
            is_short = False
            closing = True

        if not closing and self._has_pending():
            return
        if buy and self.config.allow_long and not self._in_long:
            side = OrderSide.BUY
        elif sell and self.config.allow_short and not self._in_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if closing or is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._reset_long()
            self._reset_short()
            self._deferred_entry = (side, close)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        if not self._enter(side, price):
            return
        if side == OrderSide.BUY:
            self._in_long = True
            sign = 1.0
        else:
            self._in_short = True
            sign = -1.0
        if self.config.use_take_profit:
            pct = float(self.config.take_profit_pct) / 100.0
            self._take_profit = price * (1.0 + sign * pct)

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

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._fast_highs.append(high)
        self._fast_lows.append(low)
        self._slow_highs.append(high)
        self._slow_lows.append(low)
        self._exit_highs.append(high)
        self._exit_lows.append(low)
        dc1 = int(self.config.period_dc1)
        dc2 = int(self.config.period_dc2)
        ex = int(self.config.period_exit)
        if (
            len(self._fast_highs) <= dc1
            or len(self._slow_highs) <= dc2 + self._offset
            or len(self._exit_lows) <= ex
        ):
            self._prev_close = close
            return None

        upper_fast = max(list(self._fast_highs)[-dc1:])
        lower_fast = min(list(self._fast_lows)[-dc1:])
        slow_high_slice = list(self._slow_highs)[-(dc2 + self._offset) : -self._offset or None]
        slow_low_slice = list(self._slow_lows)[-(dc2 + self._offset) : -self._offset or None]
        if not slow_high_slice or not slow_low_slice:
            self._prev_close = close
            return None
        upper_slow = max(slow_high_slice)
        lower_slow = min(slow_low_slice)
        lower_exit = min(list(self._exit_lows)[-ex:])
        upper_exit = max(list(self._exit_highs)[-ex:])

        prev_close = self._prev_close if self._prev_close is not None else close
        lag_upper_fast = (
            self._prev_upper_fast if self._prev_upper_fast is not None else upper_fast
        )
        lag_lower_fast = (
            self._prev_lower_fast if self._prev_lower_fast is not None else lower_fast
        )
        lag_upper_slow = (
            self._prev_upper_slow if self._prev_upper_slow is not None else upper_slow
        )
        lag_lower_slow = (
            self._prev_lower_slow if self._prev_lower_slow is not None else lower_slow
        )
        buy_fast = _crossed_over(prev_close, lag_upper_fast, close, lag_upper_fast)
        sel_fast = _crossed_under(prev_close, lag_lower_fast, close, lag_lower_fast)
        buy = buy_fast and close > lag_upper_slow and not self._in_long
        sell = sel_fast and close < lag_lower_slow and not self._in_short

        if self._in_long:
            base = self._exit_long_level if self._exit_long_level is not None else lower_exit
            self._exit_long_level = max(base, lower_exit)
        if self._in_short:
            base = self._exit_short_level if self._exit_short_level is not None else upper_exit
            self._exit_short_level = min(base, upper_exit)

        exit_long = False
        exit_short = False
        tp_long = False
        tp_short = False
        if trade and self._in_long and self._exit_long_level is not None:
            exit_long = _crossed_under(prev_close, self._exit_long_level, close, self._exit_long_level)
            if self.config.use_take_profit and self._take_profit is not None:
                tp_long = high >= self._take_profit and not buy
        if trade and self._in_short and self._exit_short_level is not None:
            exit_short = _crossed_over(prev_close, self._exit_short_level, close, self._exit_short_level)
            if self.config.use_take_profit and self._take_profit is not None:
                tp_short = low <= self._take_profit and not sell

        self._prev_close = close
        self._prev_upper_fast = upper_fast
        self._prev_lower_fast = lower_fast
        self._prev_upper_slow = upper_slow
        self._prev_lower_slow = lower_slow
        if not trade:
            return False, False, False, False, False, False
        return buy, sell, exit_long, exit_short, tp_long, tp_short

    def _reset_long(self) -> None:
        self._in_long = False
        self._exit_long_level = None
        self._take_profit = None

    def _reset_short(self) -> None:
        self._in_short = False
        self._exit_short_level = None
        self._take_profit = None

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
        self._fast_highs.clear()
        self._fast_lows.clear()
        self._slow_highs.clear()
        self._slow_lows.clear()
        self._exit_highs.clear()
        self._exit_lows.clear()
        self._prev_close = None
        self._prev_upper_fast = None
        self._prev_lower_fast = None
        self._prev_upper_slow = None
        self._prev_lower_slow = None
        self._in_long = False
        self._in_short = False
        self._exit_long_level = None
        self._exit_short_level = None
        self._take_profit = None
        self._exit_pending = False
        self._deferred_entry = None
