from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from statistics import fmean, pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-confirm-bracket-flip"


class _JurikMovingAverage:
    def __init__(self, period: int, phase: int, power: float) -> None:
        self._phase_ratio = 0.5 if phase < -100 else 2.5 if phase > 100 else phase / 100.0 + 1.5
        self._beta = 0.45 * (period - 1) / (0.45 * (period - 1) + 2.0)
        self._alpha = self._beta**power
        self.reset()

    def update(self, value: float) -> float:
        self._e0 = (1.0 - self._alpha) * value + self._alpha * self._e0
        self._e1 = (value - self._e0) * (1.0 - self._beta) + self._beta * self._e1
        self._e2 = (
            (self._e0 + self._phase_ratio * self._e1 - self._jma) * (1.0 - self._alpha) ** 2
            + self._alpha**2 * self._e2
        )
        self._jma = self._e2 + self._jma
        return self._jma

    def reset(self) -> None:
        self._e0 = 0.0
        self._e1 = 0.0
        self._e2 = 0.0
        self._jma = 0.0


class _PineEma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self._period - 1) + value) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Sma:
    def __init__(self, period: int) -> None:
        self._buf: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._buf.append(value)
        if len(self._buf) < self._buf.maxlen:
            return None
        self.value = sum(self._buf) / len(self._buf)
        return self.value

    def reset(self) -> None:
        self._buf.clear()
        self.value = None


class _RangeFilter:
    def __init__(self, period: int, mult: float) -> None:
        self._period = period
        self._mult = mult
        self._wper = period * 2 - 1
        self._avrng = _PineEma(period)
        self._smoothrng_ema = _PineEma(self._wper)
        self._filt: float | None = None
        self._upward = 0
        self._downward = 0
        self._prev_src: float | None = None

    def update(self, src: float) -> tuple[float | None, float | None, int, int]:
        if self._prev_src is None:
            self._prev_src = src
            return None, None, 0, 0
        avrng = self._avrng.update(abs(src - self._prev_src))
        self._prev_src = src
        if avrng is None:
            return None, None, 0, 0
        smoothrng_val = self._smoothrng_ema.update(avrng)
        if smoothrng_val is None:
            return None, None, 0, 0
        smoothrng = smoothrng_val * self._mult
        prev_filt = self._filt if self._filt is not None else src
        if src > prev_filt:
            filt = max(src - smoothrng, prev_filt)
        else:
            filt = min(src + smoothrng, prev_filt)
        if filt > prev_filt:
            self._upward = self._upward + 1
            self._downward = 0
        elif filt < prev_filt:
            self._downward = self._downward + 1
            self._upward = 0
        self._filt = filt
        hband = filt + smoothrng
        lband = filt - smoothrng
        return hband, lband, self._upward, self._downward

    def reset(self) -> None:
        self._avrng.reset()
        self._smoothrng_ema.reset()
        self._filt = None
        self._upward = 0
        self._downward = 0
        self._prev_src = None


class _ClassicAdx:
    def __init__(self, length: int) -> None:
        self._plus = _Rma(length)
        self._minus = _Rma(length)
        self._tr = _Rma(length)
        self._adx = _Rma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self.plus_di: float | None = None
        self.minus_di: float | None = None
        self.adx: float | None = None

    def update(self, high: float, low: float) -> bool:
        if self._prev_high is None or self._prev_low is None:
            self._prev_high, self._prev_low = high, low
            return False
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_high), abs(low - self._prev_low))
        self._prev_high, self._prev_low = high, low
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        tr_r = self._tr.update(tr)
        if plus_r is None or minus_r is None or tr_r is None or tr_r == 0.0:
            return False
        self.plus_di = 100.0 * plus_r / tr_r
        self.minus_di = 100.0 * minus_r / tr_r
        denom = self.plus_di + self.minus_di
        dx = 0.0 if denom == 0.0 else abs(self.plus_di - self.minus_di) / denom * 100.0
        adx = self._adx.update(dx)
        if adx is None:
            return False
        self.adx = adx
        return True

    def reset(self) -> None:
        self._plus.reset()
        self._minus.reset()
        self._tr.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self.plus_di = None
        self.minus_di = None
        self.adx = None


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


class _WiMa:
    def __init__(self, length: int) -> None:
        self._length = length
        self._value = 0.0
        self._initialized = False

    def update(self, value: float) -> float:
        if not self._initialized:
            self._value = value
            self._initialized = True
            return self._value
        self._value = (value + self._value * (self._length - 1)) / self._length
        return self._value

    def reset(self) -> None:
        self._value = 0.0
        self._initialized = False


class MultiIndicatorConfirmBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    jma_length: PositiveInt = 5
    jma_phase: int = 40
    jma_power: PositiveFloat = 2.5
    rf_period: PositiveInt = 3
    rf_mult: PositiveFloat = 1.7
    adx_length: PositiveInt = 4
    adx_threshold: PositiveFloat = 20.0
    sar_start: PositiveFloat = 0.25
    sar_increment: PositiveFloat = 0.25
    sar_max: PositiveFloat = 0.13
    rsi_length: PositiveInt = 6
    rsi_center: PositiveFloat = 45.0
    macd_fast: PositiveInt = 8
    macd_slow: PositiveInt = 8
    macd_signal: PositiveInt = 2
    z_vwap_length: PositiveInt = 2
    stdev_length: PositiveInt = 2
    volume_factor: PositiveFloat = 1.4
    volume_sma_length: PositiveInt = 10
    take_profit_long_pct: PositiveFloat = 1.7
    take_profit_short_pct: PositiveFloat = 1.8
    stop_loss_pct: PositiveFloat = 3.7
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiIndicatorConfirmBracketFlip(Strategy):
    """888 BOT core AND-gate flip with normal percent brackets.

    FMZ index 4650 (指标验证自动交易策略Indicator-Verification-Automated-Trading-Strategy.md).
    Executable Pine 888 BOT: JMA trend, range-filter band break, classic ADX DI gate,
    SAR side, volume-weighted RSI center, MAC-Z histogram, volume surge — all ANDed;
    confirmed flip entries; NORMAL stop and side-specific TP. Omitted: pyramiding,
    BB re-entry, dynamic volume leverage, backtest window gate, ATR/BOTH SL modes.
    Source ``period: 10m`` unsupported → ``1-HOUR-LAST-EXTERNAL``; bar-count inputs
    scaled by 10/60.
    2026-08-19: MAC-Z uses src stdev and VWAP RMS deviation; refresh brackets in trade.

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` replaces the account-balance ``notional_fraction``).
    Brackets are rebuilt every bar from the actual average fill; a touch, or a
    position without an average entry (e.g. after a restart), cancels open
    orders and latches reduce-only closes until flat with nothing pending, with
    no entry on that bar. Reversals close reduce-only first and open only after
    ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: MultiIndicatorConfirmBracketFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        for take_profit in (config.take_profit_long_pct, config.take_profit_short_pct):
            if not 0.1 <= take_profit < 100.0:
                raise ValueError("take-profit percentages must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._jma = _JurikMovingAverage(
            int(config.jma_length), int(config.jma_phase), float(config.jma_power)
        )
        self._prev_jma: float | None = None
        self._rf = _RangeFilter(int(config.rf_period), float(config.rf_mult))
        self._adx = _ClassicAdx(int(config.adx_length))
        self._sar = _ParabolicSar(
            float(config.sar_start), float(config.sar_increment), float(config.sar_max)
        )
        self._rsi_wima_up = _WiMa(int(config.rsi_length))
        self._rsi_wima_dn = _WiMa(int(config.rsi_length))
        self._prev_src: float | None = None
        self._fast_ma = _Sma(int(config.macd_fast))
        self._slow_ma = _Sma(int(config.macd_slow))
        self._src_window: deque[float] = deque(maxlen=int(config.stdev_length))
        self._vwap_window: deque[tuple[float, float]] = deque(maxlen=int(config.z_vwap_length))
        self._macz_signal = _Sma(int(config.macd_signal))
        self._vol_sma = _Sma(int(config.volume_sma_length))
        self._cond_ini_long = 0
        self._cond_ini_short = 0
        self._prev_long_cond = False
        self._prev_short_cond = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_condition, short_condition = signals
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        side = 1 if is_long else -1 if is_short else 0

        exit_now = side != 0 and self._bracket_exit(side, high, low)
        if exit_now or self._exit_pending:
            if self._latch_exit(side != 0) or exit_now:
                return
            is_long = is_short = False

        if self._has_pending():
            return

        if long_condition and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif short_condition and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _bracket_exit(self, side: int, high: float, low: float) -> bool:
        """Rebuild the bracket from the actual average fill; no average entry fails closed."""
        avg = self._average_entry()
        if avg is None or avg <= 0.0:
            return True
        self._set_brackets(long=side > 0)
        if side > 0:
            return low * 100.0 <= avg * (100.0 - float(self.config.stop_loss_pct)) or self._bracket_hit(
                is_long=True, high=high, low=low,
            )
        return high * 100.0 >= avg * (100.0 + float(self.config.stop_loss_pct)) or self._bracket_hit(
            is_long=False, high=high, low=low,
        )

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_brackets()
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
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
        self._clear_brackets()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        src = (high + low + close) / 3.0

        jma = self._jma.update(src)
        jma_rising = self._prev_jma is not None and jma > self._prev_jma
        jma_falling = self._prev_jma is not None and jma < self._prev_jma
        self._prev_jma = jma

        rf_out = self._rf.update(src)
        if rf_out[0] is None or rf_out[1] is None:
            return None
        hband, lband, upward, downward = rf_out

        if not self._adx.update(high, low):
            return None
        plus_di = self._adx.plus_di
        minus_di = self._adx.minus_di
        adx = self._adx.adx
        assert plus_di is not None and minus_di is not None and adx is not None

        sar = self._sar.update(high, low, close)
        if sar is None:
            return None

        if self._prev_src is None:
            self._prev_src = src
            return None
        fv_change = src - self._prev_src
        up_vol = abs(fv_change) * volume if fv_change > 0.0 else 0.0
        dn_vol = abs(fv_change) * volume if fv_change < 0.0 else 0.0
        self._prev_src = src
        upt = self._rsi_wima_up.update(up_vol)
        dnt = self._rsi_wima_dn.update(dn_vol)
        rsi_v = 0.0 if upt + dnt == 0.0 else 100.0 * upt / (upt + dnt)

        fast = self._fast_ma.update(src)
        slow = self._slow_ma.update(src)
        self._src_window.append(src)
        if fast is None or slow is None or len(self._src_window) < int(self.config.stdev_length):
            return None
        macd = fast - slow
        self._vwap_window.append((close, volume))
        if len(self._vwap_window) < int(self.config.z_vwap_length):
            return None
        vol_sum = sum(v for _, v in self._vwap_window)
        if vol_sum <= 0.0:
            return None
        mean = sum(c * v for c, v in self._vwap_window) / vol_sum
        sq_devs = [(c - mean) ** 2 for c, _ in self._vwap_window]
        vwapsd = sqrt(sum(sq_devs) / len(sq_devs))
        if vwapsd <= 1e-12:
            zscore = 0.0
        else:
            zscore = (close - mean) / vwapsd
        stdev_val = pstdev(self._src_window)
        if stdev_val <= 1e-12:
            return None
        macz = zscore + macd / stdev_val
        hist = self._macz_signal.update(macz)
        if hist is None:
            return None
        histmacz = macz - hist

        vol_sma = self._vol_sma.update(volume)
        if vol_sma is None:
            return None

        long_cond = (
            jma_rising
            and high > hband
            and upward > 0
            and plus_di > minus_di
            and adx > float(self.config.adx_threshold)
            and sar < close
            and rsi_v > float(self.config.rsi_center)
            and histmacz > 0.0
            and volume > vol_sma * float(self.config.volume_factor)
        )
        short_cond = (
            jma_falling
            and low < lband
            and downward > 0
            and plus_di < minus_di
            and adx > float(self.config.adx_threshold)
            and sar > close
            and rsi_v < float(self.config.rsi_center)
            and histmacz < 0.0
            and volume > vol_sma * float(self.config.volume_factor)
        )

        if not trade:
            self._prev_long_cond = long_cond
            self._prev_short_cond = short_cond
            return (False, False)

        long_condition = self._prev_long_cond and self._cond_ini_long == -1
        short_condition = self._prev_short_cond and self._cond_ini_short == 1

        if self._prev_long_cond:
            self._cond_ini_long = 1
        elif self._prev_short_cond:
            self._cond_ini_long = -1

        if self._prev_long_cond:
            self._cond_ini_short = 1
        elif self._prev_short_cond:
            self._cond_ini_short = -1

        self._prev_long_cond = long_cond
        self._prev_short_cond = short_cond

        return long_condition, short_condition

    def _set_brackets(self, *, long: bool) -> None:
        avg = self._average_entry()
        if avg is None or avg <= 0.0:
            return
        if long:
            tp = float(self.config.take_profit_long_pct) / 100.0
            sl = float(self.config.stop_loss_pct) / 100.0
            self._take_profit_price = avg * (1.0 + tp)
            self._stop_price = avg * (1.0 - sl)
        else:
            tp = float(self.config.take_profit_short_pct) / 100.0
            sl = float(self.config.stop_loss_pct) / 100.0
            self._take_profit_price = avg * (1.0 - tp)
            self._stop_price = avg * (1.0 + sl)

    def _bracket_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._jma.reset()
        self._prev_jma = None
        self._rf.reset()
        self._adx.reset()
        self._sar.reset()
        self._rsi_wima_up.reset()
        self._rsi_wima_dn.reset()
        self._prev_src = None
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._src_window.clear()
        self._vwap_window.clear()
        self._macz_signal.reset()
        self._vol_sma.reset()
        self._cond_ini_long = 0
        self._cond_ini_short = 0
        self._prev_long_cond = False
        self._prev_short_cond = False
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
