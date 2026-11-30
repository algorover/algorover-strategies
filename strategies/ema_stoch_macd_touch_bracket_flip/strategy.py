from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-stoch-macd-touch-bracket-flip"

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _StochKd:
    def __init__(self, length: int, smooth_k: int, smooth_d: int) -> None:
        self._lows: deque[float] = deque(maxlen=length)
        self._highs: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self._raw_k: deque[float] = deque(maxlen=smooth_k)
        self._k_vals: deque[float] = deque(maxlen=smooth_d)
        self.k: float | None = None
        self.d: float | None = None
        self._prev_k: float | None = None
        self._prev_d: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, float | None]:
        self._lows.append(low)
        self._highs.append(high)
        self._closes.append(close)
        if len(self._lows) < self._lows.maxlen:
            return None, None
        lowest = min(self._lows)
        highest = max(self._highs)
        raw = 100.0 * (close - lowest) / (highest - lowest) if highest != lowest else 50.0
        self._raw_k.append(raw)
        if len(self._raw_k) < self._raw_k.maxlen:
            return None, None
        k = sum(self._raw_k) / len(self._raw_k)
        self._k_vals.append(k)
        if len(self._k_vals) < self._k_vals.maxlen:
            return None, None
        d = sum(self._k_vals) / len(self._k_vals)
        self._prev_k = self.k
        self._prev_d = self.d
        self.k = k
        self.d = d
        return k, d

    def crossover_oversold(self, oversold: float) -> bool:
        if self.k is None or self._prev_k is None:
            return False
        return self._prev_k <= oversold and self.k > oversold

    def crossunder_overbought(self, overbought: float) -> bool:
        if self.k is None or self._prev_k is None:
            return False
        return self._prev_k >= overbought and self.k < overbought


@dataclass(frozen=True)
class _OhlcEmaSnap:
    src: float
    low: float
    high: float
    ema50: float


class EmaStochMacdTouchBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_len: PositiveInt = 50
    ema_slow_len: PositiveInt = 100
    sma_touch_len: PositiveInt = 1
    stoch_length: PositiveInt = 5
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    stoch_oversold: PositiveFloat = 20.0
    stoch_overbought: PositiveFloat = 80.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    take_profit_pct: PositiveFloat = 0.10
    stop_loss_pct: PositiveFloat = 0.10
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStochMacdTouchBracketFlip(Strategy):
    """EMA50 touch + Stochastic + MACD histogram combo with percent brackets.

    FMZ index 4538 (平滑移动平均策略组合优化Price-EMA-with-stochastic-optimization-
    based-on-machine-learning.md). Long when price/EMA50 touch cluster, K crosses
    above oversold, EMA50>EMA100, MACD hist>=0; short is the mirror. Brackets at
    Pine ``tp=sl=0.1`` (10% of entry). Touch-based ``strategy.exit`` when any of
    four prior bars cross EMA50 high/low. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``. Review 2026-08-19: ``conditionUnder`` lag-4
    uses Pine ``cross`` (either direction), not ``crossunder``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The percent stop (anchored at the signal close) cancels open
    orders and latches reduce-only closing until actually flat, with no entry on that path.
    Take-profit and touch exits close reduce-only; any entry signalled on the same bar (and
    every opposite-signal flip) is deferred until ``on_position_closed`` proves the account
    flat with no pending orders. An open position without bracket state (e.g. after a restart)
    has its brackets rebuilt from the actual ``avg_px_open``, or is closed via the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit
    latch and restart bracket rebuild.
    """

    def __init__(self, config: EmaStochMacdTouchBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema50 = ExponentialMovingAverage(int(config.ema_fast_len))
        self._ema100 = ExponentialMovingAverage(int(config.ema_slow_len))
        self._sma1 = SimpleMovingAverage(int(config.sma_touch_len))
        self._stoch = _StochKd(
            int(config.stoch_length),
            int(config.stoch_smooth_k),
            int(config.stoch_smooth_d),
        )
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._history: deque[_OhlcEmaSnap] = deque(maxlen=6)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = 0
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
        result = self._advance(bar, trade=True)
        if result is None:
            return
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_sig, short_sig, touch = result
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = False
        if in_position and not self._exit_pending:
            if not self._ensure_bracket(is_long):
                stop_hit = True
            elif is_long:
                stop_hit = low <= self._stop_price
            else:
                stop_hit = high >= self._stop_price
        if self._exit_pending or stop_hit:
            self._reset_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if in_position:
            target_hit = (high >= self._take_profit_price) if is_long else (
                low <= self._take_profit_price
            )
            if target_hit or touch:
                # Profit/touch exit; a same-bar signal re-enters only once actually flat.
                if long_sig or short_sig:
                    self._deferred_entry = (OrderSide.BUY if long_sig else OrderSide.SELL, close)
                self._reset_bracket()
                self.close_all_positions(trade_id, reduce_only=True)
                return
        if side is None or self._has_pending():
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._reset_bracket()
            self.close_all_positions(trade_id, reduce_only=True)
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

    def _ensure_bracket(self, is_long: bool) -> bool:
        """Rebuild missing/mismatched bracket state from the actual fill; False if impossible."""
        side = 1 if is_long else -1
        if self._bracket_side == side and self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        self._set_bracket(OrderSide.BUY if is_long else OrderSide.SELL,
                          float(positions[0].avg_px_open))
        return True

    def _set_bracket(self, side: OrderSide, price: float) -> None:
        tp_pct = float(self.config.take_profit_pct)
        sl_pct = float(self.config.stop_loss_pct)
        if side == OrderSide.BUY:
            self._take_profit_price = price * (1.0 + tp_pct)
            self._stop_price = price * (1.0 - sl_pct)
            self._bracket_side = 1
        else:
            self._take_profit_price = price * (1.0 - tp_pct)
            self._stop_price = price * (1.0 + sl_pct)
            self._bracket_side = -1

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._ema50.update_raw(c)
        self._ema100.update_raw(c)
        self._sma1.update_raw(c)
        k_d = self._stoch.update(h, l, c)
        self._macd_fast.update_raw(c)
        self._macd_slow.update_raw(c)
        if not all(
            x.initialized
            for x in (self._ema50, self._ema100, self._sma1, self._macd_fast, self._macd_slow)
        ):
            return None
        self._macd_signal.update_raw(float(self._macd_fast.value) - float(self._macd_slow.value))
        if not self._macd_signal.initialized or k_d == (None, None):
            return None
        out50 = float(self._ema50.value)
        out100 = float(self._ema100.value)
        hist = (float(self._macd_fast.value) - float(self._macd_slow.value)) - float(
            self._macd_signal.value
        )
        snap = _OhlcEmaSnap(src=c, low=l, high=h, ema50=out50)
        self._history.append(snap)
        if len(self._history) < 6:
            return None

        def lagged_src_cross_over(lag: int) -> bool:
            curr = self._history[-(lag + 1)]
            prev = self._history[-(lag + 2)]
            return _crossed_over(prev.src, prev.ema50, curr.src, curr.ema50)

        def lagged_src_cross_under(lag: int) -> bool:
            curr = self._history[-(lag + 1)]
            prev = self._history[-(lag + 2)]
            return _crossed_under(prev.src, prev.ema50, curr.src, curr.ema50)

        def lagged_src_cross_either(lag: int) -> bool:
            return lagged_src_cross_over(lag) or lagged_src_cross_under(lag)

        def lagged_price_cross(lag: int, use_low: bool) -> bool:
            curr = self._history[-(lag + 1)]
            prev = self._history[-(lag + 2)]
            price_prev = prev.low if use_low else prev.high
            price_curr = curr.low if use_low else curr.high
            return _crossed_over(price_prev, prev.ema50, price_curr, curr.ema50) or _crossed_under(
                price_prev,
                prev.ema50,
                price_curr,
                curr.ema50,
            )

        condition_over = any(lagged_src_cross_over(lag) for lag in range(5))
        condition_under = lagged_src_cross_either(4) or any(
            lagged_src_cross_under(lag) for lag in range(4)
        )
        touch = any(
            lagged_price_cross(lag, use_low=True) or lagged_price_cross(lag, use_low=False)
            for lag in range(1, 5)
        )
        cluster = condition_over or condition_under or touch
        cu = self._stoch.crossover_oversold(float(self.config.stoch_oversold))
        co = self._stoch.crossunder_overbought(float(self.config.stoch_overbought))
        long_sig = cluster and c >= out50 and c > out50 and cu and out50 > out100 and hist >= 0.0
        short_sig = cluster and c <= out50 and c < out50 and co and out50 < out100 and hist <= 0.0
        if not trade:
            return None
        return long_sig, short_sig, touch

    def _reset_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._set_bracket(side, price)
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

    def on_reset(self) -> None:
        self._reset_bracket()
        self._exit_pending = False
        self._deferred_entry = None
