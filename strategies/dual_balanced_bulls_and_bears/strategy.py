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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-balanced-bulls-and-bears"


class DualBalancedBullsAndBearsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: float = 50.0
    sell_level: float = -15.0
    buy_level: float = 15.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualBalancedBullsAndBears(Strategy):
    """Combine persistent 123 reversal and bull-bear balance states.

    The implementation ports FMZ strategy 430543 on one-hour bars. A position is
    held only while both component states agree. The source closes or reverses solely
    from the combined state.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A combined-state reversal closes the position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; the stopped side is not re-entered until the combined state leaves
    that side.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, exit latch and same-side re-entry block after a stop.
    """

    def __init__(self, config: DualBalancedBullsAndBearsConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.buy_level < config.sell_level:
            raise ValueError("buy_level must be greater than or equal to sell_level")

        length = int(config.length)
        k_smoothing = int(config.k_smoothing)
        d_length = int(config.d_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._raw_stoch: deque[float] = deque(maxlen=k_smoothing)
        self._fast_stoch: deque[float] = deque(maxlen=d_length)
        self._closes: deque[float] = deque(maxlen=3)
        self._reversal_position = 0
        self._balance_position = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_signal = 0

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

        signal = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_signal = 1 if is_long else -1
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if self._blocked_signal and signal != self._blocked_signal:
            self._blocked_signal = 0
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._blocked_signal:
            # Same side as the stopped position: wait until the combined state leaves it.
            return

        close = bar.close.as_double()
        if signal == 1 and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif signal == -1 and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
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

    def _advance(self, bar: Bar) -> int:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._closes[-1] if self._closes else None

        self._highs.append(high)
        self._lows.append(low)
        fast = slow = None
        if len(self._highs) == int(self.config.length):
            lowest = min(self._lows)
            span = max(self._highs) - lowest
            raw = 0.0 if span == 0.0 else 100.0 * (close - lowest) / span
            self._raw_stoch.append(raw)
            if len(self._raw_stoch) == int(self.config.k_smoothing):
                fast = sum(self._raw_stoch) / len(self._raw_stoch)
                self._fast_stoch.append(fast)
                if len(self._fast_stoch) == int(self.config.d_length):
                    slow = sum(self._fast_stoch) / len(self._fast_stoch)

        if len(self._closes) >= 2 and fast is not None and slow is not None:
            two_bars_ago = self._closes[-2]
            one_bar_ago = self._closes[-1]
            if (
                two_bars_ago < one_bar_ago
                and close > one_bar_ago
                and fast < slow
                and fast > self.config.level
            ):
                self._reversal_position = 1
            elif (
                two_bars_ago > one_bar_ago
                and close < one_bar_ago
                and fast > slow
                and fast < self.config.level
            ):
                self._reversal_position = -1

        if previous_close is not None:
            bull, bear = self._balance_values(
                open_price,
                high,
                low,
                close,
                previous_close,
            )
            balance = bear - bull
            if balance < self.config.sell_level:
                self._balance_position = -1
            elif balance >= self.config.buy_level:
                self._balance_position = 1

        self._closes.append(close)
        if self._reversal_position == self._balance_position == 1:
            signal = 1
        elif self._reversal_position == self._balance_position == -1:
            signal = -1
        else:
            signal = 0
        return -signal if self.config.reverse else signal

    @staticmethod
    def _balance_values(
        open_price: float,
        high: float,
        low: float,
        close: float,
        previous_close: float,
    ) -> tuple[float, float]:
        """Return the source indicator's bullish and bearish force values."""
        if close < open_price:
            bull = (
                max(close - open_price, high - low)
                if previous_close > open_price
                else high - low
            )
            bear = (
                max(high - previous_close, close - low)
                if previous_close < open_price
                else max(high - open_price, close - low)
            )
        elif close > open_price:
            bull = (
                max(previous_close - low, high - close)
                if previous_close > open_price
                else max(open_price - low, high - close)
            )
            bear = (
                high - low
                if previous_close > open_price
                else max(open_price - previous_close, high - low)
            )
        elif high - close > close - low:
            bull = (
                max(previous_close - open_price, high - low)
                if previous_close > open_price
                else high - low
            )
            bear = (
                max(high - previous_close, close - low)
                if previous_close < open_price
                else high - open_price
            )
        elif high - close < close - low:
            bull = (
                max(close - low, high - close)
                if close > open_price
                else open_price - low
            )
            bear = (
                high - low
                if previous_close > open_price
                else max(open_price - close, high - low)
            )
        else:
            bull = (
                max(previous_close - open_price, high - close)
                if close > open_price
                else (
                    max(open_price - low, high - close)
                    if previous_close < open_price
                    else high - low
                )
            )
            bear = (
                max(high - open_price, close - low)
                if previous_close > open_price
                else (
                    max(open_price - close, high - low)
                    if previous_close < open_price
                    else high - low
                )
            )
        return bull, bear

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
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
        self._highs.clear()
        self._lows.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._closes.clear()
        self._reversal_position = 0
        self._balance_position = 0
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_signal = 0
