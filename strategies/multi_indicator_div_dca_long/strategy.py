from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PivotBullDiv:
    """Pine pivotlow-based bullish divergence on an oscillator series."""

    def __init__(self, left: int = 5, right: int = 5, *, price_line: bool = False) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._price_line = price_line
        self._oscs: deque[float] = deque(maxlen=512)
        self._refs: deque[float] = deque(maxlen=512)
        self._closes: deque[float] = deque(maxlen=512)
        self._botc = 0

    def update(self, osc: float, ref: float, close: float) -> bool:
        self._oscs.append(osc)
        self._refs.append(ref)
        self._closes.append(close)
        signal = False
        if len(self._oscs) >= self._window:
            center = self._left
            oscs = list(self._oscs)[-self._window :]
            pivot_val = oscs[center]
            if pivot_val <= min(oscs[:center] + oscs[center + 1 :]):
                self._botc = self._left
        if self._botc > 0:
            self._botc += 1
        if len(self._oscs) >= self._left + 1:
            recent = list(self._oscs)
            cand = recent[-(self._left + 1)]
            left_slice = recent[-(self._left + 1) : -1] if self._left > 0 else []
            if left_slice and cand <= min(left_slice):
                newbot = cand
                refs = list(self._refs)
                idx = len(refs) - 1 - self._botc
                if 0 <= idx < len(refs) and self._botc > 0 and newbot < refs[idx]:
                    diff = (newbot - refs[idx]) / self._botc
                    line = newbot - diff
                    series = list(self._closes) if self._price_line else list(self._oscs)
                    empty = True
                    for x in range(1, self._botc):
                        ci = len(series) - 1 - x
                        if ci < 0:
                            empty = False
                            break
                        if series[ci] < line:
                            empty = False
                            break
                        line -= diff
                    oscs = list(self._oscs)
                    pi = len(oscs) - 1 - self._botc
                    if empty and 0 <= pi < len(oscs) and oscs[pi] < osc:
                        signal = True
        return signal

    def reset(self) -> None:
        self._oscs.clear()
        self._refs.clear()
        self._closes.clear()
        self._botc = 0


class _Vfi:
    def __init__(self, length: int, coef: float, vcoef: float, signal: int) -> None:
        self._length = length
        self._coef = coef
        self._vcoef = vcoef
        self._signal = ExponentialMovingAverage(signal)
        self._inter: deque[float] = deque(maxlen=30)
        self._vcp_hist: deque[float] = deque(maxlen=length)
        self._vol_hist: deque[float] = deque(maxlen=length + 1)
        self._prev_typical: float | None = None
        self._prev_typical2: float | None = None
        self.value = 0.0
        self.vfi_line = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float, volume: float) -> None:
        typical = (high + low + close) / 3.0
        self._vol_hist.append(volume)
        if self._prev_typical is not None and self._prev_typical > 0.0 and typical > 0.0:
            self._inter.append(log(typical) - log(self._prev_typical))
        mf = 0.0 if self._prev_typical is None else typical - self._prev_typical
        self._prev_typical = typical
        if len(self._inter) < 30 or len(self._vol_hist) < self._length + 1:
            return
        mean_inter = sum(self._inter) / len(self._inter)
        vinter = (sum((x - mean_inter) ** 2 for x in self._inter) / 30) ** 0.5
        cutoff = self._coef * vinter * close
        vave = sum(list(self._vol_hist)[-self._length - 1 : -1]) / self._length
        vmax = vave * self._vcoef
        vc = min(volume, vmax)
        vcp = vc if mf > cutoff else (-vc if mf < -cutoff else 0.0)
        self._vcp_hist.append(vcp)
        if len(self._vcp_hist) < self._length:
            return
        vfi_raw = sum(self._vcp_hist) / vave if vave else 0.0
        self.vfi_line = vfi_raw
        self._signal.update_raw(vfi_raw)
        if self._signal.initialized:
            self.value = vfi_raw - self._signal.value
            self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._inter.clear()
        self._vcp_hist.clear()
        self._vol_hist.clear()
        self._signal.reset()
        self._prev_typical = None
        self._prev_typical2 = None
        self.value = 0.0
        self.vfi_line = 0.0
        self._initialized = False


class MultiIndicatorDivDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    volatility_threshold: PositiveFloat = 1.005
    pin_threshold: PositiveFloat = 1.005
    take_profit_pct: PositiveFloat = 1.0
    add_buy_pct: PositiveFloat = 5.0
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class MultiIndicatorDivDcaLong(Strategy):
    """Seven-indicator bullish divergence plus VFI vol dip DCA long.

    FMZ index 3842 (多因子量化交易策略Quantitative-Trading-Strategy-with-Multiple-Factors.md).
    Long when any RSI/MACD/OBV/CCI/CMF/MFI/VWMACD bullish divergence or VFI vol
    dip fires; DCA adds on 5% drop from last buy; 1% TP from avg entry. Long only.
    Source ``period: 1d`` on ``1-DAY-LAST-EXTERNAL``. Pine pyramiding=40 approximated
    with repeated ``notional_fraction`` adds.

    Review 2026-08-17: divergence pivot compares osc[botc]<osc (not price vs osc);
    oscillator empty-line uses osc series; vol dip uses vfi<0 not d; DCA only on
    5% open drop (no extra vol-dip add while in position).
    """

    def __init__(self, config: MultiIndicatorDivDcaLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(21)
        self._macd_slow = ExponentialMovingAverage(55)
        self._macd_signal = ExponentialMovingAverage(8)
        self._macd_line = 0.0
        self._obv = 0.0
        self._cci_len = 20
        self._cci_closes: deque[float] = deque(maxlen=20)
        self._cmf_len = 20
        self._mfm_vol: deque[tuple[float, float]] = deque(maxlen=20)
        self._mfi_len = 14
        self._mfi_pos: deque[float] = deque(maxlen=14)
        self._mfi_neg: deque[float] = deque(maxlen=14)
        self._vw_fast = ExponentialMovingAverage(12)
        self._vw_slow = ExponentialMovingAverage(26)
        self._vw_signal = ExponentialMovingAverage(9)
        self._vw_hist = 0.0
        self._div_rsi = _PivotBullDiv(price_line=True)
        self._div_macd = _PivotBullDiv(price_line=True)
        self._div_obv = _PivotBullDiv()
        self._div_cci = _PivotBullDiv()
        self._div_cmf = _PivotBullDiv()
        self._div_mfi = _PivotBullDiv()
        self._div_vwmacd = _PivotBullDiv()
        self._vfi = _Vfi(130, 0.2, 2.5, 5)
        self._last_buy_price: float | None = None
        self._take_profit_price = 0.0
        self._prev_close: float | None = None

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
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and self._take_profit_price > 0.0 and high >= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._last_buy_price = None
            self._take_profit_price = 0.0
            is_long = False
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, vol_dip = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._enter(OrderSide.BUY, close)
            self._last_buy_price = open_px
            self._refresh_tp()
        elif is_long and self._last_buy_price is not None:
            if open_px < self._last_buy_price * (1.0 - float(self.config.add_buy_pct) / 100.0):
                self._enter(OrderSide.BUY, close)
                self._last_buy_price = open_px
                self._refresh_tp()

    def _refresh_tp(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        avg = float(positions[0].avg_px_open)
        self._take_profit_price = avg * (1.0 + float(self.config.take_profit_pct) / 100.0)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        volume = bar.volume.as_double()
        if self._prev_close is not None:
            if close > self._prev_close:
                self._obv += volume
            elif close < self._prev_close:
                self._obv -= volume
        self._prev_close = close
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            self._macd_line = self._macd_fast.value - self._macd_slow.value
            self._macd_signal.update_raw(self._macd_line)
        self._cci_closes.append(close)
        cci = 0.0
        if len(self._cci_closes) >= self._cci_len:
            window = list(self._cci_closes)
            sma = sum(window) / len(window)
            mad = sum(abs(c - sma) for c in window) / len(window)
            cci = 0.0 if mad == 0.0 else (close - sma) / (0.015 * mad)
        hl = high - low
        mfm = 0.0 if hl == 0.0 else ((close - low) - (high - close)) / hl
        self._mfm_vol.append((mfm * volume, volume))
        cmf = 0.0
        if len(self._mfm_vol) >= self._cmf_len:
            mfv = sum(x[0] for x in self._mfm_vol)
            vol = sum(x[1] for x in self._mfm_vol)
            cmf = mfv / vol if vol else 0.0
        tp = (high + low + close) / 3.0
        if self._prev_close is not None:
            change = tp - ((high + low + self._prev_close) / 3.0)
            if change > 0:
                self._mfi_pos.append(tp * volume)
            elif change < 0:
                self._mfi_neg.append(tp * volume)
        mfi = 50.0
        if len(self._mfi_pos) >= self._mfi_len and len(self._mfi_neg) >= self._mfi_len:
            sp = sum(self._mfi_pos) / self._mfi_len
            sn = sum(self._mfi_neg) / self._mfi_len
            mfi = 100.0 - 100.0 / (1.0 + sp / sn) if sn else 100.0
        self._vw_fast.update_raw(close)
        self._vw_slow.update_raw(close)
        if self._vw_fast.initialized and self._vw_slow.initialized:
            self._vw_hist = self._vw_fast.value - self._vw_slow.value
            self._vw_signal.update_raw(self._vw_hist)
        if not self._rsi.initialized:
            return None
        al_rsi = self._div_rsi.update(self._rsi.value, low, close)
        al_macd = self._div_macd.update(self._macd_line, low, close) if self._macd_signal.initialized else False
        al_obv = self._div_obv.update(self._obv, self._obv, close)
        al_cci = self._div_cci.update(cci, cci, close) if len(self._cci_closes) >= self._cci_len else False
        al_cmf = self._div_cmf.update(cmf, cmf, close) if len(self._mfm_vol) >= self._cmf_len else False
        al_mfi = self._div_mfi.update(mfi, mfi, close) if len(self._mfi_pos) >= self._mfi_len else False
        al_vwmacd = (
            self._div_vwmacd.update(self._vw_hist, self._vw_hist, close)
            if self._vw_signal.initialized
            else False
        )
        self._vfi.update(high, low, close, volume)
        vol_pct = (high - low) / open_px if open_px else 0.0
        pin_pct = (high - close) / open_px if close > open_px else (close - low) / open_px if open_px else 0.0
        vol_dip = (
            (vol_pct >= float(self.config.volatility_threshold) or pin_pct >= float(self.config.pin_threshold))
            and self._vfi.initialized
            and self._vfi.vfi_line < 0.0
        )
        long_sig = al_rsi or al_macd or al_obv or al_cci or al_cmf or al_mfi or al_vwmacd or vol_dip
        if not trade:
            return False, False
        return long_sig, vol_dip

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.instrument.multiplier)
        )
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
        self._mfm_vol.clear()
        self._mfi_pos.clear()
        self._mfi_neg.clear()
        self._vw_fast.reset()
        self._vw_slow.reset()
        self._vw_signal.reset()
        for div in (
            self._div_rsi,
            self._div_macd,
            self._div_obv,
            self._div_cci,
            self._div_cmf,
            self._div_mfi,
            self._div_vwmacd,
        ):
            div.reset()
        self._vfi.reset()
        self._obv = 0.0
        self._last_buy_price = None
        self._take_profit_price = 0.0
        self._prev_close = None
