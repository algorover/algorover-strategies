from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "indicator-rating-atr-trail-flip"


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


def _rating_ma(ma: float, src: float) -> float:
    if ma == src:
        return 0.0
    return 1.0 if ma < src else -1.0


def _rating_bool(buy: bool, sell: bool) -> float:
    if buy:
        return 1.0
    if sell:
        return -1.0
    return 0.0


class IndicatorRatingAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    strong_bound: PositiveFloat = 0.5
    use_long: bool = True
    use_short: bool = True
    rating_mode: str = "all"
    atr_length: PositiveInt = 42
    stop_atr_mult: PositiveFloat = 3.0
    trail_atr_mult: PositiveFloat = 5.0
    trail_offset_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class IndicatorRatingAtrTrailFlip(Strategy):
    """Multi-indicator consensus rating with ATR stop and trail flip.

    FMZ index 4666 (Profit-rate-theory-volatility-index-quantification-strategy.md).
    Aggregates SMA/EMA/HMA/VWMA/Ichimoku MA ratings plus RSI, Stoch, CCI, DMI, AO,
    MACD, StochRSI, WPR, Bull/Bear and UO oscillator scores; long when
    ``tradeSignal > 0.5``, short when ``< -0.5``. ATR(14) stop 3x and trail 5x/2x.
    Source ``period: 3h`` (Binance unsupported) → ``1-HOUR-LAST-EXTERNAL`` with
    bar-count lengths scaled ×3 (180/60).
    Review 2026-08-19: StochRSI D-line and K/D crossover gate aligned with Pine.

    Managed runtime contract (V3): openings are sized only by the shared
    capital-fraction decision with the Runtime exposure snapshot. A flip closes
    the open position reduce-only first and opens the new side in
    ``on_position_closed`` once flat with no pending orders (dropped at the next
    bar). The source ATR stop/trail is kept as the loss exit; a hit cancels
    orders and latches reduce-only closes until actually flat with nothing
    pending, with no entry on that path. After a restart an open position with no
    stop state gets the ATR stop rebuilt from its average entry price, or is
    closed through the latch when ATR is not ready.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    flip, exit latch and restart stop rebuild.
    """

    _MA_PERIODS = (30, 60, 90, 150, 300, 600)

    def __init__(self, config: IndicatorRatingAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.rating_mode not in {"all", "mas", "oscillators"}:
            raise ValueError("rating_mode must be all, mas, or oscillators")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=620)
        self._highs: deque[float] = deque(maxlen=620)
        self._lows: deque[float] = deque(maxlen=620)
        self._volumes: deque[float] = deque(maxlen=620)
        self._sma: dict[int, deque[float]] = {p: deque(maxlen=p) for p in self._MA_PERIODS}
        self._ema: dict[int, ExponentialMovingAverage] = {
            p: ExponentialMovingAverage(p) for p in self._MA_PERIODS
        }
        self._price_ema = ExponentialMovingAverage(150)
        self._bull_ema = ExponentialMovingAverage(39)
        self._rsi = RelativeStrengthIndex(42, ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(36)
        self._macd_slow = ExponentialMovingAverage(78)
        self._macd_signal = ExponentialMovingAverage(27)
        self._atr = _WilderAtr(int(config.atr_length))
        self._rsi_for_stoch: deque[float] = deque(maxlen=42)
        self._stoch_k_raw: deque[float] = deque(maxlen=9)
        self._stoch_k: deque[float] = deque(maxlen=9)
        self._stoch_rsi_raw: deque[float] = deque(maxlen=9)
        self._stoch_rsi_k: deque[float] = deque(maxlen=9)
        self._prev_rsi = 0.0
        self._prev_cci = 0.0
        self._prev_k = 0.0
        self._prev_d = 0.0
        self._prev_stoch_rsi_k = 0.0
        self._prev_stoch_rsi_d = 0.0
        self._prev_ao = 0.0
        self._prev_ao2 = 0.0
        self._prev_mom = 0.0
        self._prev_wr = 0.0
        self._prev_bear = 0.0
        self._prev_bull = 0.0
        self._prev_close = 0.0
        self._plus_dm: deque[float] = deque(maxlen=42)
        self._minus_dm: deque[float] = deque(maxlen=42)
        self._tr_hist: deque[float] = deque(maxlen=42)
        self._prev_adx_plus = 0.0
        self._prev_adx_minus = 0.0
        self._stop_price = 0.0
        self._trail_active = False
        self._entry_price = 0.0
        self._best_price = 0.0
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        exit_hit = False
        if in_position:
            if self._stop_price <= 0.0 and not self._rebuild_exit(long=is_long):
                exit_hit = True  # no recoverable stop state: close rather than hold unprotected
            elif self._manage_exit(long=is_long, high=high, low=low):
                exit_hit = True

        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, _trade_signal = signals
        if self.config.use_long and long_sig and not is_long:
            side = OrderSide.BUY
        elif self.config.use_short and short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_exit_state()
        if self._deferred_entry is None:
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
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _rebuild_exit(self, *, long: bool) -> bool:
        """Rebuild the ATR stop from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._atr.value is None:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_exit(long=long, entry=entry)
        return self._stop_price > 0.0

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _arm_exit(self, *, long: bool, entry: float) -> None:
        atr_val = self._atr.value or 0.0
        mult = float(self.config.stop_atr_mult)
        self._entry_price = entry
        self._best_price = entry
        self._trail_active = False
        self._stop_price = entry - mult * atr_val if long else entry + mult * atr_val

    def _clear_exit_state(self) -> None:
        self._stop_price = 0.0
        self._trail_active = False
        self._entry_price = 0.0
        self._best_price = 0.0

    def _manage_exit(self, *, long: bool, high: float, low: float) -> bool:
        atr_val = self._atr.value
        if atr_val is None or self._stop_price <= 0.0:
            return False
        trail_start = float(self.config.trail_atr_mult) * atr_val
        trail_offset = float(self.config.trail_offset_atr_mult) * atr_val
        if long:
            if high > self._best_price:
                self._best_price = high
            if not self._trail_active and self._best_price - self._entry_price >= trail_start:
                self._trail_active = True
            if self._trail_active:
                trail_stop = self._best_price - trail_offset
                if trail_stop > self._stop_price:
                    self._stop_price = trail_stop
            return low <= self._stop_price
        if low < self._best_price:
            self._best_price = low
        if not self._trail_active and self._entry_price - self._best_price >= trail_start:
            self._trail_active = True
        if self._trail_active:
            trail_stop = self._best_price + trail_offset
            if trail_stop < self._stop_price:
                self._stop_price = trail_stop
        return high >= self._stop_price

    def _donchian(self, length: int) -> tuple[float, float]:
        lows = list(self._lows)[-length:]
        highs = list(self._highs)[-length:]
        return min(lows), max(highs)

    def _sma_val(self, period: int) -> float | None:
        buf = self._sma[period]
        if len(buf) < period:
            return None
        return sum(buf) / period

    def _hma(self, length: int = 27) -> float | None:
        if len(self._closes) < length:
            return None
        half = max(1, length // 2)
        sqrt_len = max(1, round(sqrt(length)))
        closes = list(self._closes)

        def wma(seq: list[float], n: int) -> float:
            weights = range(1, n + 1)
            return sum(v * w for v, w in zip(seq[-n:], weights)) / sum(weights)

        raw: list[float] = []
        for end in range(length, len(closes) + 1):
            window = closes[end - length : end]
            raw.append(2 * wma(window, half) - wma(window, length))
        if len(raw) < sqrt_len:
            return None
        return sum(raw[-sqrt_len:]) / sqrt_len

    def _vwma(self, period: int = 60) -> float | None:
        if len(self._closes) < period:
            return None
        pv = sum(c * v for c, v in zip(list(self._closes)[-period:], list(self._volumes)[-period:]))
        vol = sum(list(self._volumes)[-period:])
        return None if vol == 0.0 else pv / vol

    def _cci(self, period: int = 60) -> float | None:
        if len(self._closes) < period:
            return None
        values = list(self._closes)[-period:]
        mean = sum(values) / period
        dev = sum(abs(v - mean) for v in values) / period
        if dev == 0.0:
            return 0.0
        return (values[-1] - mean) / (0.015 * dev)

    def _ao(self) -> float | None:
        if len(self._closes) < 102:
            return None
        hl2 = [(h + l) / 2 for h, l in zip(list(self._highs)[-102:], list(self._lows)[-102:])]
        return sum(hl2[-15:]) / 15 - sum(hl2) / len(hl2)

    def _mom(self, period: int = 30) -> float | None:
        if len(self._closes) <= period:
            return None
        return self._closes[-1] - self._closes[-1 - period]

    def _wpr(self, period: int = 42) -> float | None:
        if len(self._highs) < period:
            return None
        hh = max(list(self._highs)[-period:])
        ll = min(list(self._lows)[-period:])
        if hh == ll:
            return -50.0
        return -100.0 * (hh - self._closes[-1]) / (hh - ll)

    def _uo(self) -> float | None:
        if len(self._closes) < 85:
            return None
        closes = list(self._closes)
        highs = list(self._highs)
        lows = list(self._lows)

        def bp_sum(n: int) -> tuple[float, float]:
            bp = tr = 0.0
            for i in range(-n, 0):
                tl = min(lows[i], closes[i - 1])
                bp += closes[i] - tl
                tr += max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
            return bp, tr

        bp7, tr7 = bp_sum(21)
        bp14, tr14 = bp_sum(42)
        bp28, tr28 = bp_sum(84)
        if tr7 == 0 or tr14 == 0 or tr28 == 0:
            return None
        return 100.0 * ((bp7 / tr7) * 4 + (bp14 / tr14) * 2 + bp28 / tr28) / 7

    def _dmi(self) -> tuple[float, float, float] | None:
        if len(self._tr_hist) < 42:
            return None
        tr_sum = sum(self._tr_hist)
        if tr_sum == 0:
            return None
        plus = 100.0 * sum(self._plus_dm) / tr_sum
        minus = 100.0 * sum(self._minus_dm) / tr_sum
        adx = abs(plus - minus) / max(plus + minus, 1e-9) * 100.0
        return plus, minus, adx

    def _calc_rating_ma(self, close: float) -> tuple[float, float]:
        rating = 0.0
        count = 0.0
        for period in self._MA_PERIODS:
            sma_v = self._sma_val(period)
            if sma_v is not None:
                rating += _rating_ma(sma_v, close)
                count += 1.0
            ema = self._ema[period]
            if ema.initialized:
                rating += _rating_ma(float(ema.value), close)
                count += 1.0
        hma = self._hma()
        if hma is not None:
            rating += _rating_ma(hma, close)
            count += 1.0
        vwma = self._vwma()
        if vwma is not None:
            rating += _rating_ma(vwma, close)
            count += 1.0
        if len(self._highs) >= 156:
            c9_l, c9_h = self._donchian(27)
            b26_l, b26_h = self._donchian(78)
            l52_l, l52_h = self._donchian(156)
            conv = (c9_l + c9_h) / 2.0
            base = (b26_l + b26_h) / 2.0
            lead1 = (conv + base) / 2.0
            lead2 = (l52_l + l52_h) / 2.0
            prev_close = self._prev_close
            bull = (
                lead1 > lead2
                and close > lead1
                and close < base
                and prev_close < conv
                and close > conv
            )
            bear = (
                lead2 > lead1
                and close < lead2
                and close > base
                and prev_close > conv
                and close < conv
            )
            rating += _rating_bool(bull, bear)
            count += 1.0
        return (rating / count if count else 0.0), count

    def _stoch(self) -> tuple[float, float] | None:
        if len(self._highs) < 42:
            return None
        hh = max(list(self._highs)[-42:])
        ll = min(list(self._lows)[-42:])
        close = self._closes[-1]
        raw = 50.0 if hh == ll else 100.0 * (close - ll) / (hh - ll)
        self._stoch_k_raw.append(raw)
        if len(self._stoch_k_raw) < 9:
            return None
        k = sum(self._stoch_k_raw) / 9.0
        self._stoch_k.append(k)
        if len(self._stoch_k) < 9:
            return None
        d = sum(self._stoch_k) / 9.0
        return k, d

    def _stoch_rsi(self) -> tuple[float, float] | None:
        if len(self._rsi_for_stoch) < 42:
            return None
        low_r = min(self._rsi_for_stoch)
        high_r = max(self._rsi_for_stoch)
        cur = self._rsi_for_stoch[-1]
        raw = 50.0 if high_r == low_r else 100.0 * (cur - low_r) / (high_r - low_r)
        self._stoch_rsi_raw.append(raw)
        if len(self._stoch_rsi_raw) < 9:
            return None
        k = sum(self._stoch_rsi_raw) / 9.0
        self._stoch_rsi_k.append(k)
        if len(self._stoch_rsi_k) < 9:
            return None
        d = sum(self._stoch_rsi_k) / 9.0
        return k, d

    def _calc_rating_other(self, close: float) -> tuple[float, float]:
        rating = 0.0
        count = 0.0
        down_trend = self._price_ema.initialized and close < float(self._price_ema.value)
        up_trend = self._price_ema.initialized and close > float(self._price_ema.value)

        if self._rsi.initialized:
            rsi_val = float(self._rsi.value) * 100.0
            rating += _rating_bool(rsi_val < 30 and self._prev_rsi < rsi_val, rsi_val > 70 and self._prev_rsi > rsi_val)
            count += 1.0
            self._prev_rsi = rsi_val
            self._rsi_for_stoch.append(rsi_val)

        stoch = self._stoch()
        if stoch is not None:
            k, d = stoch
            rating += _rating_bool(
                k < 20 and d < 20 and k > d and self._prev_k < self._prev_d,
                k > 80 and d > 80 and k < d and self._prev_k > self._prev_d,
            )
            count += 1.0
            self._prev_k, self._prev_d = k, d

        cci_val = self._cci()
        if cci_val is not None:
            rating += _rating_bool(cci_val < -100 and cci_val > self._prev_cci, cci_val > 100 and cci_val < self._prev_cci)
            count += 1.0
            self._prev_cci = cci_val

        dmi = self._dmi()
        if dmi is not None:
            plus, minus, adx = dmi
            rating += _rating_bool(
                adx > 20 and self._prev_adx_plus < self._prev_adx_minus and plus > minus,
                adx > 20 and self._prev_adx_plus > self._prev_adx_minus and plus < minus,
            )
            count += 1.0
            self._prev_adx_plus, self._prev_adx_minus = plus, minus

        ao = self._ao()
        if ao is not None:
            rating += _rating_bool(
                (self._prev_ao <= 0 < ao) or (ao > 0 and self._prev_ao > 0 and ao > self._prev_ao and self._prev_ao2 > self._prev_ao),
                (self._prev_ao >= 0 > ao) or (ao < 0 and self._prev_ao < 0 and ao < self._prev_ao and self._prev_ao2 < self._prev_ao),
            )
            count += 1.0
            self._prev_ao2, self._prev_ao = self._prev_ao, ao

        mom = self._mom()
        if mom is not None:
            rating += _rating_bool(mom > self._prev_mom, mom < self._prev_mom)
            count += 1.0
            self._prev_mom = mom

        if self._macd_signal.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            signal_line = float(self._macd_signal.value)
            rating += _rating_bool(macd_line > signal_line, macd_line < signal_line)
            count += 1.0

        stoch_rsi = self._stoch_rsi()
        if stoch_rsi is not None:
            k, d = stoch_rsi
            rating += _rating_bool(
                down_trend
                and k < 20
                and d < 20
                and k > d
                and self._prev_stoch_rsi_k < self._prev_stoch_rsi_d,
                up_trend
                and k > 80
                and d > 80
                and k < d
                and self._prev_stoch_rsi_k > self._prev_stoch_rsi_d,
            )
            count += 1.0
            self._prev_stoch_rsi_k, self._prev_stoch_rsi_d = k, d

        wr = self._wpr()
        if wr is not None:
            rating += _rating_bool(wr < -80 and wr > self._prev_wr, wr > -20 and wr < self._prev_wr)
            count += 1.0
            self._prev_wr = wr

        if self._bull_ema.initialized:
            high = self._highs[-1]
            low = self._lows[-1]
            bull_power = high - float(self._bull_ema.value)
            bear_power = low - float(self._bull_ema.value)
            rating += _rating_bool(
                up_trend and bear_power < 0 and bear_power > self._prev_bear,
                down_trend and bull_power > 0 and bull_power < self._prev_bull,
            )
            count += 1.0
            self._prev_bear, self._prev_bull = bear_power, bull_power

        uo = self._uo()
        if uo is not None:
            rating += _rating_bool(uo > 70, uo < 30)
            count += 1.0

        return (rating / count if count else 0.0), count

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._prev_close = self._closes[-1] if self._closes else close
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        for period in self._MA_PERIODS:
            self._sma[period].append(close)
            self._ema[period].update_raw(close)
        self._price_ema.update_raw(close)
        self._bull_ema.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._atr.update(high, low, close)

        if len(self._closes) >= 2:
            prev_high = self._highs[-2]
            prev_low = self._lows[-2]
            prev_close = self._closes[-2]
            up_move = high - prev_high
            down_move = prev_low - low
            plus_dm = up_move if up_move > down_move and up_move > 0 else 0.0
            minus_dm = down_move if down_move > up_move and down_move > 0 else 0.0
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            self._plus_dm.append(plus_dm)
            self._minus_dm.append(minus_dm)
            self._tr_hist.append(tr)

        macd_line = None
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)

        if len(self._closes) < 600:
            return None
        if not (self._rsi.initialized and self._macd_signal.initialized and self._atr.value is not None):
            return None

        rating_ma, _ = self._calc_rating_ma(close)
        rating_other, _ = self._calc_rating_other(close)
        parts = [v for v in (rating_ma, rating_other) if v == v]
        rating_total = sum(parts) / len(parts) if parts else 0.0
        mode = self.config.rating_mode
        trade_signal = rating_total
        if mode == "mas":
            trade_signal = rating_ma
        elif mode == "oscillators":
            trade_signal = rating_other
        bound = float(self.config.strong_bound)
        long_sig = trade_signal > bound
        short_sig = trade_signal < -bound
        if not trade:
            return long_sig, short_sig, trade_signal
        return long_sig, short_sig, trade_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._arm_exit(long=side == OrderSide.BUY, entry=price)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        for buf in self._sma.values():
            buf.clear()
        for ema in self._ema.values():
            ema.reset()
        self._price_ema.reset()
        self._bull_ema.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._clear_exit_state()
        self._exit_pending = False
        self._deferred_entry = None
