from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fvg-multisignal-adaptive-trend-flip"

def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 1.0 / period
    return alpha * value + (1.0 - alpha) * prev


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

    def reset(self) -> None:
        self._up = self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []
        self.initialized = False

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
            self.initialized = True
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        self.initialized = True
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()
        self.initialized = False


class _EmaMacd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.macd = 0.0
        self.signal_line = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.macd)
        if self._signal.initialized:
            self.signal_line = float(self._signal.value)
            self.initialized = True

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.macd = 0.0
        self.signal_line = 0.0
        self.initialized = False


class _SuperTrend:
    def __init__(self, atr_period: int, multiplier: float) -> None:
        self._atr = _WilderAtr(atr_period)
        self._mult = multiplier
        self._upper: float | None = None
        self._lower: float | None = None
        self._prev_close: float | None = None
        self._prev_line: float | None = None
        self.direction = 0
        self.line = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        atr = self._atr.update(high, low, close)
        if atr is None:
            self._prev_close = close
            return
        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self._mult * atr
        basic_lower = midpoint - self._mult * atr
        prev_upper = self._upper
        prev_lower = self._lower
        prev_close = self._prev_close
        if prev_upper is None or prev_close is None or prev_close > prev_upper:
            upper = basic_upper
        else:
            upper = min(basic_upper, prev_upper)
        if prev_lower is None or prev_close is None or prev_close < prev_lower:
            lower = basic_lower
        else:
            lower = max(basic_lower, prev_lower)
        if self._prev_line is None or prev_upper is None:
            direction = 1
        elif self._prev_line == prev_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self._upper = upper
        self._lower = lower
        self.direction = direction
        self.line = lower if direction < 0 else upper
        self._prev_line = self.line
        self._prev_close = close
        self.initialized = True

    def reset(self) -> None:
        self._atr.reset()
        self._upper = self._lower = self._prev_close = self._prev_line = None
        self.direction = 0
        self.line = 0.0
        self.initialized = False


class FvgMultisignalAdaptiveTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fvg_size_pct: PositiveFloat = 0.25
    atr_period: PositiveInt = 14
    rsi_period: PositiveInt = 7
    use_supertrend: bool = True
    use_trend_filter: bool = False
    use_volume: bool = True
    ema_trend_length: PositiveInt = 200
    ema_signal_length: PositiveInt = 21
    breakout_length: PositiveInt = 5
    volume_ma_length: PositiveInt = 10
    volume_spike_mult: PositiveFloat = 1.8
    trail_atr_mult: PositiveFloat = 0.75
    stop_atr_mult: PositiveFloat = 1.2
    target_atr_mult: PositiveFloat = 4.0
    trail_points_atr_mult: PositiveFloat = 3.0
    trail_offset_atr_mult: PositiveFloat = 0.8
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FvgMultisignalAdaptiveTrendFlip(Strategy):
    """FVG, MACD, SuperTrend, RSI, and price-action adaptive trend flip.

    FMZ index 4726 (智能多维度自适应趋势交易系统). Executable Pine combines FVG gaps,
    RSI/MACD/SuperTrend filters, breakout and VWAP rejection legs, EMA200 trend-change
    entries, and dual ATR trail/stop exits. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Managed capital-fraction sizing replaces Pine ATR-based
    sizing. VWAP resets each UTC day (Pine session VWAP approximation).
    Review 2026-08-19: breakout/breakdown compare ``close`` to ``ta.highest/lowest``
    including the current bar (not prior bars only).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An EMA200 trend flip closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The source ATR trail/stop/target exits are kept; because the
    close-relative ATR stop is re-anchored every bar, an added ``stop_loss_pct`` loss exit
    (not in the source) is measured from the actual average entry price (``avg_px_open``)
    on completed bars, so it is rebuilt after a restart; a hit cancels open orders and
    latches reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FvgMultisignalAdaptiveTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema200 = ExponentialMovingAverage(int(config.ema_trend_length))
        self._ema21 = ExponentialMovingAverage(int(config.ema_signal_length))
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._macd1 = _EmaMacd(5, 13, 5)
        self._macd2 = _EmaMacd(4, 11, 3)
        self._st1 = _SuperTrend(10, 3.0)
        self._st2 = _SuperTrend(7, 3.0)
        self._atr = _WilderAtr(int(config.atr_period))
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._highs: deque[float] = deque(maxlen=int(config.breakout_length))
        self._lows: deque[float] = deque(maxlen=int(config.breakout_length))
        self._bar_highs: deque[float] = deque(maxlen=3)
        self._bar_lows: deque[float] = deque(maxlen=3)
        self._market_trend = 0
        self._prev_market_trend = 0
        self._trail_price = 0.0
        self._long_entry_price = 0.0
        self._short_entry_price = 0.0
        self._vwap_num = 0.0
        self._vwap_den = 0.0
        self._vwap_day: int | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return
        atr = signals["atr"]

        if signals["reset_trail_long"]:
            self._trail_price = close
        if signals["reset_trail_short"]:
            self._trail_price = close

        if is_long and atr > 0.0:
            self._trail_price = max(self._trail_price, close)
            trail_stop = self._trail_price - float(self.config.trail_atr_mult) * atr
            stop2 = close - float(self.config.stop_atr_mult) * atr
            limit2 = (
                self._long_entry_price + float(self.config.target_atr_mult) * atr
                if self._long_entry_price > 0.0
                else 0.0
            )
            if low <= trail_stop or low <= stop2 or (limit2 > 0.0 and high >= limit2):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
                self._long_entry_price = 0.0

        if is_short and atr > 0.0:
            self._trail_price = min(self._trail_price if self._trail_price > 0.0 else close, close)
            trail_stop = self._trail_price + float(self.config.trail_atr_mult) * atr
            stop2 = close + float(self.config.stop_atr_mult) * atr
            limit2 = (
                self._short_entry_price - float(self.config.target_atr_mult) * atr
                if self._short_entry_price > 0.0
                else 0.0
            )
            if high >= trail_stop or high >= stop2 or (limit2 > 0.0 and low <= limit2):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
                self._short_entry_price = 0.0

        if self._has_pending():
            return

        flat = not is_long and not is_short
        if signals["trend_long"]:
            if not is_long:
                self._open(OrderSide.BUY, close)
            self._long_entry_price = close
            self._short_entry_price = 0.0
        elif signals["trend_short"]:
            if not is_short:
                self._open(OrderSide.SELL, close)
            self._short_entry_price = close
            self._long_entry_price = 0.0
        elif signals["long_signal"] and flat:
            self._open(OrderSide.BUY, close)
            self._long_entry_price = close
        elif signals["short_signal"] and flat:
            self._open(OrderSide.SELL, close)
            self._short_entry_price = close

    def _open(self, side: OrderSide, price: float) -> None:
        if not self._is_flat():
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        ts_day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date().toordinal()
        if self._vwap_day != ts_day:
            self._vwap_day = ts_day
            self._vwap_num = 0.0
            self._vwap_den = 0.0
        typical = (high + low + close) / 3.0
        self._vwap_num += typical * volume
        self._vwap_den += volume
        vwap = self._vwap_num / self._vwap_den if self._vwap_den > 0.0 else close

        self._ema200.update_raw(close)
        self._ema21.update_raw(close)
        self._rsi.update(close)
        self._macd1.update(close)
        self._macd2.update(close)
        self._st1.update(high, low, close)
        self._st2.update(high, low, close)
        atr_val = self._atr.update(high, low, close)
        self._volume_ma.update_raw(volume)
        self._highs.append(high)
        self._lows.append(low)
        self._bar_highs.append(high)
        self._bar_lows.append(low)

        if (
            not self._ema200.initialized
            or not self._ema21.initialized
            or not self._rsi.initialized
            or not self._macd1.initialized
            or not self._macd2.initialized
            or not self._st1.initialized
            or not self._st2.initialized
            or atr_val is None
            or not self._atr.initialized
            or not self._volume_ma.initialized
            or len(self._bar_highs) < 3
        ):
            return None

        self._prev_market_trend = self._market_trend
        if close > float(self._ema200.value):
            self._market_trend = 1
        elif close < float(self._ema200.value):
            self._market_trend = -1
        else:
            self._market_trend = 0
        trend_changed = self._market_trend != self._prev_market_trend

        fvg_pct = float(self.config.fvg_size_pct)
        highs = list(self._bar_highs)
        lows = list(self._bar_lows)
        bullish_fvg = (
            lows[1] > highs[0] and (lows[1] - highs[0]) / highs[0] * 100.0 >= fvg_pct
        ) or (lows[2] > highs[1] and (lows[2] - highs[1]) / highs[1] * 100.0 >= fvg_pct)
        bearish_fvg = (
            highs[1] < lows[0] and (lows[0] - highs[1]) / lows[0] * 100.0 >= fvg_pct
        ) or (highs[2] < lows[1] and (lows[1] - highs[2]) / lows[1] * 100.0 >= fvg_pct)

        rsi = self._rsi.value
        macd_bull = self._macd1.macd > self._macd1.signal_line
        macd_bear = self._macd1.macd < self._macd1.signal_line
        macd2_bull = self._macd2.macd > self._macd2.signal_line
        macd2_bear = self._macd2.macd < self._macd2.signal_line

        vol_ok = True
        if self.config.use_volume:
            vol_ok = volume > float(self._volume_ma.value) * float(self.config.volume_spike_mult)

        breakout_len = int(self.config.breakout_length)
        breakout_long = (
            len(self._highs) >= breakout_len
            and close > max(self._highs)
            and vol_ok
        )
        breakdown_short = (
            len(self._lows) >= breakout_len
            and close < min(self._lows)
            and vol_ok
        )

        mid = (high + low) / 2.0
        bullish_rejection = low < vwap and close > mid and close > open_px
        bearish_rejection = high > vwap and close < mid and close < open_px

        long_base = (
            (bullish_fvg and rsi < 35.0 and macd_bull)
            or (bullish_fvg and rsi < 38.0 and self._st2.direction == 1)
            or (breakout_long and macd2_bull)
            or (bullish_rejection and close > float(self._ema21.value))
        )
        short_base = (
            (bearish_fvg and rsi > 65.0 and macd_bear)
            or (bearish_fvg and rsi > 62.0 and self._st2.direction == -1)
            or (breakdown_short and macd2_bear)
            or (bearish_rejection and close < float(self._ema21.value))
        )

        st_ok_long = not self.config.use_supertrend or self._st1.direction == 1
        st_ok_short = not self.config.use_supertrend or self._st1.direction == -1
        trend_ok_long = not self.config.use_trend_filter or self._market_trend == 1
        trend_ok_short = not self.config.use_trend_filter or self._market_trend == -1
        long_signal = long_base and st_ok_long and trend_ok_long
        short_signal = short_base and st_ok_short and trend_ok_short

        reset_trail_long = long_signal or (trend_changed and self._market_trend == 1)
        reset_trail_short = short_signal or (trend_changed and self._market_trend == -1)
        trend_long = trend_changed and self._market_trend == 1
        trend_short = trend_changed and self._market_trend == -1

        if not trade:
            return None
        return {
            "long_signal": long_signal,
            "short_signal": short_signal,
            "trend_long": trend_long,
            "trend_short": trend_short,
            "reset_trail_long": reset_trail_long,
            "reset_trail_short": reset_trail_short,
            "atr": float(atr_val),
        }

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
        self._ema200.reset()
        self._ema21.reset()
        self._rsi.reset()
        self._macd1.reset()
        self._macd2.reset()
        self._st1.reset()
        self._st2.reset()
        self._atr.reset()
        self._volume_ma.reset()
        self._highs.clear()
        self._lows.clear()
        self._bar_highs.clear()
        self._bar_lows.clear()
        self._market_trend = 0
        self._prev_market_trend = 0
        self._trail_price = 0.0
        self._long_entry_price = 0.0
        self._short_entry_price = 0.0
        self._vwap_num = 0.0
        self._vwap_den = 0.0
        self._vwap_day = None
        self._exit_pending = False
        self._deferred_entry = None
