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


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


@dataclass(frozen=True)
class _Ohlc:
    open: float
    high: float
    low: float
    close: float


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


def _pattern_signals(bars: list[_Ohlc], rsi_val: float) -> tuple[bool, bool]:
    if len(bars) < 3:
        return False, False
    c0, c1, c2 = bars[-1], bars[-2], bars[-3]
    lows5 = [b.low for b in bars[-5:]]
    highs5 = [b.high for b in bars[-5:]]
    hammer = (
        c0.close > c0.open
        and c0.low == min(lows5)
        and (c0.high - c0.low) > 2.0 * (c0.close - c0.open)
    )
    shooting = (
        c0.close < c0.open
        and c0.high == max(highs5)
        and (c0.high - c0.low) > 2.0 * (c0.open - c0.close)
    )
    morning = (
        c2.close < c2.open
        and c1.close < c1.open
        and c0.close > c0.open
        and c0.close > c1.close
    )
    evening = (
        c2.close > c2.open
        and c1.close > c1.open
        and c0.close < c0.open
        and c0.close < c1.close
    )
    long_pat = hammer or morning or rsi_val < 30.0
    short_pat = shooting or evening or rsi_val > 70.0
    return long_pat, short_pat


STRATEGY_SLUG = "ema-rsi-pattern-vol-breakout-bracket"


class EmaRsiPatternVolBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    long_ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_long_threshold: PositiveFloat = 45.0
    rsi_short_threshold: PositiveFloat = 55.0
    atr_length: PositiveInt = 14
    stop_loss_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiPatternVolBreakoutBracket(Strategy):
    """EMA crossover with RSI, candlestick patterns and ATR brackets.

    FMZ index 3916 (Multi-Indicator-Dynamic-Volatility-Breakout-Strategy-EMA-Trend-Confirmation-with-RSI-Overbought-Oversold-and-Candlestick-Pattern-Analysis.md).
    Long on close crossing above short EMA with RSI/pattern filter above long EMA.
    Short mirror below long EMA. ATR stop and 2x take-profit multiples per Pine.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry (with its ATR brackets) until ``on_position_closed`` proves the
    account flat with no pending orders. The ATR stop fixed at the entry signal close is the
    loss exit; a bracket breach, or a position without known brackets (restart/external),
    closes reduce-only and latches (cancel open orders, keep closing) until actually flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit latch.
    """

    def __init__(self, config: EmaRsiPatternVolBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema: float | None = None
        self._prev_ema: float | None = None
        self._long_ema: float | None = None
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._bars: deque[_Ohlc] = deque(maxlen=6)
        self._prev_close: float | None = None
        self._vol_stop = 0.0
        self._take_profit = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(is_long, high, low)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        atr_val = self._atr.value
        if atr_val is None:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, float(atr_val))
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close, float(atr_val))

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, atr_val)

    def _open(self, side: OrderSide, close: float, atr_val: float) -> None:
        self._set_brackets(entry=close, long=side == OrderSide.BUY, atr=atr_val)
        if not self._enter(side, close):
            self._clear_brackets()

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._prev_ema = self._ema
        self._ema = _ema_next(self._ema, close, int(self.config.ema_length))
        self._long_ema = _ema_next(self._long_ema, close, int(self.config.long_ema_length))
        self._rsi.update(close)
        self._atr.update(high, low, close)
        self._bars.append(_Ohlc(open=open_, high=high, low=low, close=close))
        if not (
            self._ema is not None
            and self._long_ema is not None
            and self._rsi.initialized
            and self._prev_close is not None
            and self._prev_ema is not None
        ):
            self._prev_close = close
            return None
        rsi_val = self._rsi.value
        long_pat, short_pat = _pattern_signals(list(self._bars), rsi_val)
        cross_up = _crossed_over(self._prev_close, self._prev_ema, close, self._ema)
        cross_dn = _crossed_under(self._prev_close, self._prev_ema, close, self._ema)
        long_sig = (
            cross_up
            and rsi_val < float(self.config.rsi_long_threshold)
            and long_pat
            and close > self._long_ema
        )
        short_sig = (
            cross_dn
            and rsi_val > float(self.config.rsi_short_threshold)
            and short_pat
            and close < self._long_ema
        )
        self._prev_close = close
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, long: bool, atr: float) -> None:
        sl_mult = float(self.config.stop_loss_atr_mult)
        tp_mult = float(self.config.take_profit_atr_mult) * 2.0
        if long:
            self._vol_stop = entry - atr * sl_mult
            self._take_profit = entry + atr * tp_mult
        else:
            self._vol_stop = entry + atr * sl_mult
            self._take_profit = entry - atr * tp_mult

    def _bracket_hit(self, is_long: bool, high: float, low: float) -> bool:
        if self._vol_stop <= 0.0 or self._take_profit <= 0.0:
            # Position without known brackets (restart/external): exit rather than hold.
            return True
        if is_long:
            return low <= self._vol_stop or high >= self._take_profit
        return high >= self._vol_stop or low <= self._take_profit

    def _clear_brackets(self) -> None:
        self._vol_stop = 0.0
        self._take_profit = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._ema = self._prev_ema = self._long_ema = None
        self._prev_close = None
        self._bars.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
