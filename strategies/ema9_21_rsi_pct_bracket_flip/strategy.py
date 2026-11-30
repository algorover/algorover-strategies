from __future__ import annotations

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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


STRATEGY_SLUG = "ema9-21-rsi-pct-bracket-flip"


class Ema921RsiPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    fill_stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema921RsiPctBracketFlip(Strategy):
    """EMA 9/21 crossover with RSI confirmation and percent brackets.

    FMZ index 5722 (Advanced-Momentum-Trend-EMA-Crossover-Strategy-with-RSI-Confirmation-
    System.md). Long on ``crossover(ema9, ema21)`` with ``rsi > 50``; short on crossunder
    with ``rsi < 50``. Brackets at 1%/2% from bar close; opposite EMA cross closes leg.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A flip, or a same-bar re-entry after a bracket/cross exit,
    closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    brackets are refreshed from each bar close, so they do not bound loss from entry; the
    added ``fill_stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    bar breaches that percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    fill_stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema921RsiPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.fill_stop_loss_pct < 100:
            raise ValueError("fill_stop_loss_pct must be at least 0.1 and below 100")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_long = False
        self._exit_short = False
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._stop_price > 0.0 and (
            (is_long and (low <= self._stop_price or high >= self._take_profit_price))
            or (is_short and (high >= self._stop_price or low <= self._take_profit_price))
        )
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)

        # Always advance indicators, even while exiting.
        long_entry, short_entry = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = bracket_hit = False
        if self._has_pending():
            return

        closing = in_position and (
            bracket_hit or (is_long and self._exit_long) or (is_short and self._exit_short)
        )
        if closing:
            is_long = is_short = False
        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if side is None:
            if closing:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            elif is_long or is_short:
                # Source behaviour: brackets are refreshed from each bar close.
                self._set_brackets(close, long=is_long)
            return
        if in_position:
            # Close the old position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update(close)
        fast = float(self._ema_fast.value) if self._ema_fast.initialized else None
        slow = float(self._ema_slow.value) if self._ema_slow.initialized else None

        if (
            fast is None
            or slow is None
            or not self._rsi.initialized
            or self._prev_fast is None
            or self._prev_slow is None
        ):
            if fast is not None:
                self._prev_fast = fast
            if slow is not None:
                self._prev_slow = slow
            return False, False

        rsi = self._rsi.value
        long_entry = _crossed_over(self._prev_fast, self._prev_slow, fast, slow) and rsi > 50.0
        short_entry = _crossed_under(self._prev_fast, self._prev_slow, fast, slow) and rsi < 50.0
        self._exit_long = _crossed_under(self._prev_fast, self._prev_slow, fast, slow)
        self._exit_short = _crossed_over(self._prev_fast, self._prev_slow, fast, slow)
        self._prev_fast = fast
        self._prev_slow = slow
        if not trade:
            return False, False
        return long_entry, short_entry

    def _set_brackets(self, close: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + tp)
        else:
            self._stop_price = close * (1.0 + sl)
            self._take_profit_price = close * (1.0 - tp)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        pct = float(self.config.fill_stop_loss_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._set_brackets(price, long=side == OrderSide.BUY)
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
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
