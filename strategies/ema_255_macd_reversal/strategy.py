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


STRATEGY_SLUG = "ema-255-macd-reversal"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _entry_sides(
    *,
    close: float,
    ema: float,
    atr: float,
    ema_expander: float,
    ema_reverse_entry: bool,
    prev_macd: float,
    prev_signal: float,
    macd: float,
    signal: float,
    trade_reverse: bool,
) -> tuple[OrderSide | None, OrderSide | None]:
    """Return order sides for the source long-ID and short-ID signals."""
    upper = ema + atr * ema_expander
    lower = ema - atr * ema_expander
    ema_buy = close > upper if ema_reverse_entry else close < lower
    ema_sell = close < lower if ema_reverse_entry else close > upper
    long_signal = ema_buy and _crossed_over(prev_macd, prev_signal, macd, signal)
    short_signal = ema_sell and _crossed_under(prev_macd, prev_signal, macd, signal)
    long_side = OrderSide.SELL if trade_reverse else OrderSide.BUY
    short_side = OrderSide.BUY if trade_reverse else OrderSide.SELL
    return (long_side if long_signal else None, short_side if short_signal else None)


def _swing_exit_prices(
    *,
    side: OrderSide,
    entry: float,
    swing_low: float,
    swing_high: float,
    sl_expander: float,
    tp_expander: float,
) -> tuple[float, float]:
    """Reproduce the source's asymmetric long and short exit formulas."""
    if side == OrderSide.BUY:
        stop = swing_low * (1.0 - sl_expander)
        take_profit = entry + (entry - swing_low) * (1.0 - tp_expander)
        return stop, take_profit
    stop = swing_high * (1.0 + sl_expander)
    take_profit = entry - (swing_high - entry) * (1.0 + tp_expander * 100.0)
    return stop, take_profit


class Ema255MacdReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_reverse: bool = False
    ema_reverse_entry: bool = True
    ema_length: PositiveInt = 255
    ema_expander: PositiveFloat = 5.0
    macd_multiplier: PositiveInt = 1
    use_swing_exits: bool = True
    swing_lookback: PositiveInt = 20
    sl_expander: float = 0.0
    tp_expander: float = 0.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Ema255MacdReversal(Strategy):
    """15-minute EMA-band and MACD reversal strategy from FMZ 427379.

    The default source logic buys above the upper EMA/ATR band and sells below
    the lower band because its EMA reverse-entry switch is enabled. MACD uses
    12/26/9 periods multiplied by one common integer. Swing exits are frozen
    when an entry signal is submitted and retain the source's exact formulas.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry (with its frozen swing levels) until
    ``on_position_closed`` proves the account flat with no pending orders. Swing exits and
    the added ``stop_loss_pct`` backstop (distance from the actual average entry price,
    active even when swing exits are disabled) close reduce-only and latch (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (order_fraction 1.0 of
    initial_capital), close-then-open reversal, stop_loss_pct backstop and exit latch.
    """

    def __init__(self, config: Ema255MacdReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if float(config.sl_expander) < 0.0 or float(config.tp_expander) < 0.0:
            raise ValueError("exit expanders must be non-negative")

        multiplier = int(config.macd_multiplier)
        self.instrument: Instrument | None = None
        self.bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._macd_fast = ExponentialMovingAverage(12 * multiplier)
        self._macd_slow = ExponentialMovingAverage(26 * multiplier)
        self._macd_signal = ExponentialMovingAverage(9 * multiplier)
        self._atr_period = 100
        self._atr_seed: list[float] = []
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.bar_type, start=start)
        self.subscribe_bars(self.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if not in_position and self._entry_price > 0.0:
            self._reset_position_state()

        low = bar.low.as_double()
        high = bar.high.as_double()
        swing_exit = self.config.use_swing_exits and self._entry_price > 0.0 and (
            (is_long and (low <= self._stop_price or high >= self._take_profit_price))
            or (is_short and (high >= self._stop_price or low <= self._take_profit_price))
        )
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or swing_exit or stop_hit:
            if in_position:
                self._reset_position_state()
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            is_long = is_short = in_position = False

        side = self._advance(bar, trade=True)
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return

        entry = bar.close.as_double()
        stop_price = take_profit_price = 0.0
        if self.config.use_swing_exits:
            stop_price, take_profit_price = _swing_exit_prices(
                side=side,
                entry=entry,
                swing_low=min(self._lows),
                swing_high=max(self._highs),
                sl_expander=float(self.config.sl_expander),
                tp_expander=float(self.config.tp_expander),
            )
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._reset_position_state()
            self._deferred_entry = (side, entry, stop_price, take_profit_price)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._open(side, entry, stop_price, take_profit_price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, entry, stop_price, take_profit_price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, entry, stop_price, take_profit_price)

    def _open(self, side: OrderSide, entry: float, stop_price: float, take_profit_price: float) -> None:
        quantity = self._qty(entry)
        if quantity is None:
            self._reset_position_state()
            return
        self._entry_price = entry
        self._stop_price = stop_price
        self._take_profit_price = take_profit_price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_atr(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self._atr is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == self._atr_period:
                self._atr = sum(self._atr_seed) / self._atr_period
            return
        self._atr = (
            self._atr * (self._atr_period - 1) + true_range
        ) / self._atr_period

    def _advance(self, bar: Bar, *, trade: bool) -> OrderSide | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous_macd = self._previous_macd
        previous_signal = self._previous_signal

        self._lows.append(low)
        self._highs.append(high)
        self._update_atr(high, low, close)
        self._ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not all(
            indicator.initialized
            for indicator in (self._ema, self._macd_fast, self._macd_slow)
        ):
            return None

        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None
        signal = float(self._macd_signal.value)
        self._previous_macd = macd
        self._previous_signal = signal

        if (
            not trade
            or self._atr is None
            or previous_macd is None
            or previous_signal is None
            or len(self._lows) < int(self.config.swing_lookback)
        ):
            return None
        long_side, short_side = _entry_sides(
            close=close,
            ema=float(self._ema.value),
            atr=self._atr,
            ema_expander=float(self.config.ema_expander),
            ema_reverse_entry=bool(self.config.ema_reverse_entry),
            prev_macd=previous_macd,
            prev_signal=previous_signal,
            macd=macd,
            signal=signal,
            trade_reverse=bool(self.config.trade_reverse),
        )
        return long_side or short_side

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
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

    def _reset_position_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.bar_type)

    def on_reset(self) -> None:
        self._atr_seed.clear()
        self._atr = None
        self._previous_close = None
        self._previous_macd = None
        self._previous_signal = None
        self._lows.clear()
        self._highs.clear()
        self._reset_position_state()
        self._exit_pending = False
        self._deferred_entry = None
