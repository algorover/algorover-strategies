from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log, sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def pivotlow_confirmed(values: deque[float], left: int, right: int) -> float | None:
    """Return pivot value at t-right when confirmed at current bar (left, right)."""
    if len(values) < left + right + 1:
        return None
    window = list(values)
    pivot_idx = len(window) - right - 1
    pivot_val = window[pivot_idx]
    segment = window[pivot_idx - left : pivot_idx + right + 1]
    if pivot_val > min(segment):
        return None
    return pivot_val


def pivotlow_immediate(values: deque[float], left: int) -> float | None:
    if len(values) < left + 1:
        return None
    window = list(values)
    pivot_val = window[-1]
    segment = window[-left - 1 :]
    if pivot_val > min(segment):
        return None
    return pivot_val


class BullishDivDetector:
    """Pine-compatible bullish regular divergence on lows or an indicator series."""

    def __init__(self, *, on_indicator: bool = False, left: int = 5, right: int = 5) -> None:
        self.on_indicator = on_indicator
        self.left = left
        self.right = right
        self._lows: deque[float] = deque(maxlen=4000)
        self._closes: deque[float] = deque(maxlen=4000)
        self._indicator: deque[float] = deque(maxlen=4000)
        self._botc = 0

    def update(self, *, low: float, close: float, indicator: float) -> bool:
        self._lows.append(low)
        self._closes.append(close)
        self._indicator.append(indicator)
        confirmed = pivotlow_confirmed(self._lows if not self.on_indicator else self._indicator, self.left, self.right)
        if confirmed is not None:
            self._botc = self.right
        else:
            self._botc += 1
        newbot = pivotlow_immediate(self._lows if not self.on_indicator else self._indicator, self.left)
        if newbot is None or self._botc <= 0 or len(self._lows) <= self._botc:
            return False
        if self.on_indicator:
            prior_ref = self._indicator[-1 - self._botc]
            if newbot >= prior_ref:
                return False
            check_series = list(self._indicator)
        else:
            prior_ref = self._lows[-1 - self._botc]
            if newbot >= prior_ref:
                return False
            check_series = list(self._closes)
        diff = (newbot - prior_ref) / self._botc
        line = newbot - diff
        empty = True
        for offset in range(1, self._botc):
            idx = -1 - offset
            if check_series[idx] < line:
                empty = False
                break
            line -= diff
        if not empty:
            return False
        prior_ind = self._indicator[-1 - self._botc]
        return prior_ind < indicator


class MultiFactorDivPyramidLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    volatility_threshold: PositiveFloat = 1.005
    pin_threshold: PositiveFloat = 1.005
    take_profit_pct: PositiveFloat = 1.0
    add_drop_pct: PositiveFloat = 5.0
    notional_fraction: PositiveFloat = 0.10
    add_notional_fraction: PositiveFloat = 0.10
    warmup_days: PositiveInt = 200


class MultiFactorDivPyramidLong(Strategy):
    """Multi-indicator bullish divergence entries with VFI dip filter and pyramiding.

    FMZ index 3253 (Multi-factor-Quantitative-Trading-Strategy.md). Long when any
    of RSI/MACD/OBV/CCI/CMF/MFI/VWMACD bullish divergence detectors fires or
    the VFI volatility dip filter passes. Adds on open below last entry by 5%.
    Take-profit at 1% above average entry. Long-only NETTING pyramiding.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine ``use_bar_magnifier``
    omitted. ``notional_fraction`` / ``add_notional_fraction`` replace Pine
    default percent-of-equity sizing.

    Changelog 2026-08-14: VFI ``inter``/``mf`` now use prior bar ``hlc3`` like
    Pine ``typical[1]``, not ``close[1]`` mixed with current high/low.
    """

    def __init__(self, config: MultiFactorDivPyramidLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0 or config.add_notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(21)
        self._macd_slow = ExponentialMovingAverage(55)
        self._macd_signal = ExponentialMovingAverage(8)
        self._cci_closes: deque[float] = deque(maxlen=20)
        self._cmf_mfv_sma = SimpleMovingAverage(20)
        self._cmf_vol_sma = SimpleMovingAverage(20)
        self._mfi_tp: deque[float] = deque(maxlen=14)
        self._mfi_vol: deque[float] = deque(maxlen=14)
        self._vwmacd_fast = ExponentialMovingAverage(12)
        self._vwmacd_slow = ExponentialMovingAverage(26)
        self._vwmacd_signal = ExponentialMovingAverage(9)
        self._obv = 0.0
        self._prev_close: float | None = None
        self._prev_typical: float | None = None
        self._vfi_hist: deque[float] = deque(maxlen=130)
        self._vfi_ema: float | None = None
        self._vfi_signal_ema: float | None = None
        self._inter_hist: deque[float] = deque(maxlen=30)
        self._volume_hist: deque[float] = deque(maxlen=131)
        self._div_rsi = BullishDivDetector(on_indicator=False)
        self._div_macd = BullishDivDetector(on_indicator=False)
        self._div_obv = BullishDivDetector(on_indicator=True)
        self._div_cci = BullishDivDetector(on_indicator=True)
        self._div_cmf = BullishDivDetector(on_indicator=True)
        self._div_mfi = BullishDivDetector(on_indicator=True)
        self._div_vwmacd = BullishDivDetector(on_indicator=True)
        self._last_buy_price: float | None = None
        self._macd_line = 0.0
        self._histogram = 0.0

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
        if signals is None or self._has_pending():
            return
        long_sig, add_sig, tp_hit = signals
        if tp_hit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._last_buy_price = None
            return
        open_px = bar.open.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if long_sig and not is_long:
            self._enter(open_px, initial=True)
        elif add_sig and is_long:
            self._enter(open_px, initial=False)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            self._macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(self._macd_line)
        self._vwmacd_fast.update_raw(close)
        self._vwmacd_slow.update_raw(close)
        if self._vwmacd_fast.initialized and self._vwmacd_slow.initialized:
            vwmacd = float(self._vwmacd_fast.value) - float(self._vwmacd_slow.value)
            self._vwmacd_signal.update_raw(vwmacd)
            self._histogram = vwmacd - float(self._vwmacd_signal.value)
        if prev_close is not None:
            if close > prev_close:
                self._obv += volume
            elif close < prev_close:
                self._obv -= volume
        typical = (high + low + close) / 3.0
        if (
            self._prev_typical is not None
            and self._prev_typical > 0.0
            and typical > 0.0
        ):
            self._inter_hist.append(log(typical) - log(self._prev_typical))
        self._volume_hist.append(volume)
        cci = self._calc_cci(close)
        cmf = self._calc_cmf(high, low, close, volume)
        mfi = self._calc_mfi(high, low, close, volume)
        vfi, vol_condition = self._calc_vfi(high, low, close, open_px, volume, typical)
        if not self._rsi.initialized or not self._macd_signal.initialized:
            self._prev_close = close
            return None
        rsi = float(self._rsi.value)
        al_rsi = self._div_rsi.update(low=low, close=close, indicator=rsi)
        al_macd = self._div_macd.update(low=low, close=close, indicator=self._macd_line)
        al_obv = self._div_obv.update(low=low, close=close, indicator=self._obv)
        al_cci = self._div_cci.update(low=low, close=close, indicator=cci)
        al_cmf = self._div_cmf.update(low=low, close=close, indicator=cmf)
        al_mfi = self._div_mfi.update(low=low, close=close, indicator=mfi)
        al_vwmacd = self._div_vwmacd.update(low=low, close=close, indicator=self._histogram)
        long_condition = (
            al_rsi or al_macd or al_obv or al_cci or al_cmf or al_mfi or al_vwmacd or vol_condition
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        add_sig = False
        if (
            self._last_buy_price is not None
            and open_px < self._last_buy_price * (1.0 - float(self.config.add_drop_pct) / 100.0)
            and is_long
        ):
            add_sig = True
        tp_hit = False
        if is_long:
            entry = self._avg_entry()
            if entry is not None and high >= entry * (1.0 + float(self.config.take_profit_pct) / 100.0):
                tp_hit = True
        self._prev_close = close
        self._prev_typical = typical
        if not trade:
            return None
        return long_condition, add_sig, tp_hit

    def _calc_cci(self, close: float) -> float:
        self._cci_closes.append(close)
        if len(self._cci_closes) < 20:
            return 0.0
        window = list(self._cci_closes)
        sma = sum(window) / len(window)
        mad = sum(abs(x - sma) for x in window) / len(window)
        denom = 0.015 * mad if mad > 0 else 1e-9
        return (close - sma) / denom

    def _calc_mfi(self, high: float, low: float, close: float, volume: float) -> float:
        typical = (high + low + close) / 3.0
        self._mfi_tp.append(typical * volume)
        self._mfi_vol.append(volume)
        if len(self._mfi_tp) < 14:
            return 0.0
        pos_flow = 0.0
        neg_flow = 0.0
        tp_list = list(self._mfi_tp)
        for idx in range(1, len(tp_list)):
            if tp_list[idx] > tp_list[idx - 1]:
                pos_flow += tp_list[idx]
            elif tp_list[idx] < tp_list[idx - 1]:
                neg_flow += tp_list[idx]
        if neg_flow == 0.0:
            return 100.0
        ratio = pos_flow / neg_flow
        return 100.0 - 100.0 / (1.0 + ratio)

    def _calc_cmf(self, high: float, low: float, close: float, volume: float) -> float:
        span = high - low
        mfm = ((close - low) - (high - close)) / span if span > 0.0 else 0.0
        mfv = mfm * volume
        self._cmf_mfv_sma.update_raw(mfv)
        self._cmf_vol_sma.update_raw(volume)
        if not self._cmf_mfv_sma.initialized or not self._cmf_vol_sma.initialized:
            return 0.0
        vol_sma = float(self._cmf_vol_sma.value)
        if vol_sma == 0.0:
            return 0.0
        return float(self._cmf_mfv_sma.value) / vol_sma

    def _calc_vfi(
        self,
        high: float,
        low: float,
        close: float,
        open_px: float,
        volume: float,
        typical: float,
    ) -> tuple[float, bool]:
        if len(self._inter_hist) >= 30 and len(self._volume_hist) >= 131:
            vinter = sqrt(
                sum((x - sum(self._inter_hist) / len(self._inter_hist)) ** 2 for x in self._inter_hist)
                / len(self._inter_hist),
            )
            cutoff = 0.2 * vinter * close
            vave = sum(list(self._volume_hist)[-131:-1]) / 130.0
            vmax = vave * 2.5
            vc = volume if volume < vmax else vmax
            if self._prev_typical is None:
                return 0.0, False
            mf = typical - self._prev_typical
            vcp = vc if mf > cutoff else (-vc if mf < -cutoff else 0.0)
            self._vfi_hist.append(vcp)
            if len(self._vfi_hist) >= 130 and vave > 0.0:
                vfi = sum(self._vfi_hist) / vave
                self._vfi_signal_ema = ema_next(self._vfi_signal_ema, vfi, 5)
                volatility_pct = (high - low) / open_px if open_px > 0 else 0.0
                pin_pct = (
                    (high - close) / open_px if close > open_px else (close - low) / open_px
                ) if open_px > 0 else 0.0
                voldip = (
                    volatility_pct >= float(self.config.volatility_threshold)
                    or pin_pct >= float(self.config.pin_threshold)
                )
                vol_condition = voldip and vfi < 0.0
                return vfi, vol_condition
        return 0.0, False

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float, *, initial: bool) -> None:
        fraction = (
            self.config.notional_fraction if initial else self.config.add_notional_fraction
        )
        quantity = self._qty(price, float(fraction))
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._last_buy_price = price

    def _qty(self, price: float, fraction: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * fraction / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._cci_closes.clear()
        self._cmf_mfv_sma.reset()
        self._cmf_vol_sma.reset()
        self._mfi_tp.clear()
        self._mfi_vol.clear()
        self._vwmacd_fast.reset()
        self._vwmacd_slow.reset()
        self._vwmacd_signal.reset()
        self._obv = 0.0
        self._prev_close = None
        self._prev_typical = None
        self._vfi_hist.clear()
        self._vfi_ema = None
        self._vfi_signal_ema = None
        self._inter_hist.clear()
        self._volume_hist.clear()
        self._last_buy_price = None
