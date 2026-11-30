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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-rsi-macd-supertrend-pct-bracket-flip"

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _PineSuperTrend:
    """Pine v5 ``ta.supertrend`` direction (1 uptrend, -1 downtrend)."""

    def __init__(self, factor: float, atr_period: int) -> None:
        self._factor = factor
        self._atr = _WilderAtr(atr_period)
        self.direction = 1
        self._up = 0.0
        self._down = 0.0
        self._prev_close: float | None = None
        self._ready = False

    def update(self, high: float, low: float, close: float) -> bool:
        atr_val = self._atr.update(high, low, close)
        if atr_val is None:
            return False
        hl2 = (high + low) / 2.0
        basic_up = hl2 - self._factor * atr_val
        basic_down = hl2 + self._factor * atr_val
        if not self._ready:
            self._up = basic_up
            self._down = basic_down
            self._prev_close = close
            self._ready = True
            return True
        prev_close = self._prev_close if self._prev_close is not None else close
        prev_up, prev_down = self._up, self._down
        up = max(basic_up, prev_up) if prev_close > prev_up else basic_up
        down = min(basic_down, prev_down) if prev_close < prev_down else basic_down
        if self.direction == -1 and close > prev_down:
            self.direction = 1
        elif self.direction == 1 and close < prev_up:
            self.direction = -1
        self._up = up
        self._down = down
        self._prev_close = close
        return True

    @property
    def initialized(self) -> bool:
        return self._ready


class EmaCrossRsiMacdSupertrendPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_buy_floor: PositiveFloat = 40.0
    rsi_sell_ceiling: PositiveFloat = 60.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    supertrend_factor: PositiveFloat = 3.0
    supertrend_atr_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 0.05
    take_profit_pct: PositiveFloat = 0.10
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossRsiMacdSupertrendPctBracketFlip(Strategy):
    """EMA cross with RSI, MACD, SuperTrend and percent brackets.

    FMZ index 3980 (Multi-Indicator-Adaptive-Trend-Trading-Strategy.md). Long on EMA9/21
    bullish cross with RSI between 40-70, MACD above signal and SuperTrend up; short on
    bearish cross with RSI 30-60, MACD below signal and SuperTrend down. Closes opposing
    side before flip. Stop 5% and take profit 10% fixed at entry. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Trailing/breakeven Pine exits omitted (crypto 24/7).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. Brackets are recorded only when an entry is submitted; an
    open position without recorded brackets (e.g. after a restart) has them rebuilt from
    the actual average entry price, and a net position without a strategy position record
    is closed. A stop hit cancels open orders and latches reduce-only closing until flat
    with nothing pending. ``stop_loss_pct``/``take_profit_pct`` are fractions (0.05 = 5%).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket rebuild from the actual fill and exit latch.
    Changelog 2026-08-18: SuperTrend band lock uses prior bar close (Pine ``close[1]``).
    """

    def __init__(self, config: EmaCrossRsiMacdSupertrendPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._supertrend = _PineSuperTrend(
            float(config.supertrend_factor),
            int(config.supertrend_atr_length),
        )
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position and not self._exit_pending and not self._has_pending():
            self._clear_brackets()
        if in_position and self._stop_price <= 0.0:
            self._rebuild_brackets(long=is_long)
        stop_hit = in_position and self._stop_hit(high, low, long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._take_profit_price > 0.0 and (
            (is_long and high >= self._take_profit_price)
            or (is_short and low <= self._take_profit_price)
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(price, long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._clear_brackets()
        self._open(side, price)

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
        self._clear_brackets()
        return False

    def _strategy_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _rebuild_brackets(self, *, long: bool) -> None:
        """Restore missing brackets (e.g. after a restart) from the actual average entry."""
        entry = self._strategy_entry()
        if entry is not None:
            self._set_brackets(entry, long=long)

    def _stop_hit(self, high: float, low: float, *, long: bool) -> bool:
        if self._strategy_entry() is None or self._stop_price <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return low <= self._stop_price if long else high >= self._stop_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        st_ready = self._supertrend.update(high, low, close)
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and st_ready
            and self._supertrend.initialized
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value) * 100.0
        signal_line = float(self._macd_signal.value)
        buy_cross = _crossed_over(self._prev_fast, self._prev_slow, ema_fast, ema_slow)
        sell_cross = _crossed_under(self._prev_fast, self._prev_slow, ema_fast, ema_slow)
        self._prev_fast, self._prev_slow = ema_fast, ema_slow

        buy_sig = (
            buy_cross
            and rsi_val > float(self.config.rsi_buy_floor)
            and rsi_val < 70.0
            and macd_line > signal_line
            and self._supertrend.direction == 1
        )
        sell_sig = (
            sell_cross
            and rsi_val < float(self.config.rsi_sell_ceiling)
            and rsi_val > 30.0
            and macd_line < signal_line
            and self._supertrend.direction == -1
        )
        if not trade:
            return buy_sig, sell_sig
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
