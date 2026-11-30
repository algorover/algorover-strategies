from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, HullMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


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


class _OrionComposite:
    """Composite Orion signal curve before HMA supersmooth."""

    def __init__(self) -> None:
        self._ema12 = ExponentialMovingAverage(12)
        self._ema26 = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(8)
        self._highs8: deque[float] = deque(maxlen=8)
        self._lows8: deque[float] = deque(maxlen=8)
        self._closes21: deque[float] = deque(maxlen=22)
        self._sma21_history: deque[float] = deque(maxlen=12)
        self._rsi_d = _WilderRsi(8)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._plus_rma = 0.0
        self._minus_rma = 0.0
        self._tr_rma = 0.0
        self._adx_count = 0
        self._rsi_e = _WilderRsi(8)
        self._vol_sum20: deque[float] = deque(maxlen=20)
        self._rsi_f = _WilderRsi(8)
        self._highs14: deque[float] = deque(maxlen=14)
        self._lows14: deque[float] = deque(maxlen=14)
        self._stoch_sma: deque[float] = deque(maxlen=2)
        self._rsi_g = _WilderRsi(8)
        self.ready = False

    def update(self, high: float, low: float, close: float, volume: float) -> float | None:
        self._ema12.update_raw(close)
        self._ema26.update_raw(close)
        if not self._ema12.initialized or not self._ema26.initialized:
            self._stash_bar(high, low, close, volume)
            return None
        macd = self._ema12.value - self._ema26.value
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            self._stash_bar(high, low, close, volume)
            return None
        a = (macd - self._macd_signal.value) / 10.0

        self._highs8.append(high)
        self._lows8.append(low)
        if len(self._highs8) < 8:
            self._stash_bar(high, low, close, volume)
            return None
        hh8 = max(self._highs8)
        ll8 = min(self._lows8)
        b = -100.0 * (hh8 - close) / (hh8 - ll8) if hh8 != ll8 else 0.0

        self._closes21.append(close)
        if len(self._closes21) < 21:
            self._stash_bar(high, low, close, volume)
            return None
        window21 = list(self._closes21)[-21:]
        sma21 = sum(window21) / 21.0
        stdev21 = sqrt(sum((x - sma21) ** 2 for x in window21) / 21.0)
        if stdev21 == 0.0:
            c = 0.0
        else:
            c = 100.0 * (close + 2.0 * stdev21 - sma21) / (4.0 * stdev21)
        self._sma21_history.append(sma21)

        d_src = close - (self._sma21_history[-12] if len(self._sma21_history) >= 12 else sma21)
        self._rsi_d.update(d_src)
        if not self._rsi_d.initialized:
            self._stash_bar(high, low, close, volume)
            return None
        d = self._rsi_d.value * 2.0 - 100.0

        change_high = high - self._prev_high if self._prev_high is not None else 0.0
        change_low = low - self._prev_low if self._prev_low is not None else 0.0
        plus_dm = change_high if change_high > change_low and change_high > 0.0 else 0.0
        minus_dm = change_low if change_low > change_high and change_low > 0.0 else 0.0
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._adx_count += 1
        if self._adx_count == 1:
            self._plus_rma = plus_dm
            self._minus_rma = minus_dm
            self._tr_rma = tr
        else:
            self._plus_rma = plus_dm
            self._minus_rma = minus_dm
            self._tr_rma = tr
        plus_di = 100.0 * self._plus_rma / self._tr_rma if self._tr_rma else 0.0
        minus_di = 100.0 * self._minus_rma / self._tr_rma if self._tr_rma else 0.0
        self._rsi_e.update(plus_di - minus_di)
        if not self._rsi_e.initialized:
            self._stash_bar(high, low, close, volume)
            return None
        e = self._rsi_e.value * 2.0 - 100.0

        self._vol_sum20.append(volume)
        if len(self._vol_sum20) < 20:
            self._stash_bar(high, low, close, volume)
            return None
        vol_sum = sum(self._vol_sum20)
        vwap_part = (vol_sum - volume) / vol_sum + (volume * close / vol_sum)
        denom = (close + vwap_part) / 2.0
        f_src = (vwap_part / denom) * 100.0 if denom else 100.0
        self._rsi_f.update(f_src)
        if not self._rsi_f.initialized:
            self._stash_bar(high, low, close, volume)
            return None
        f = self._rsi_f.value - 100.0

        self._highs14.append(high)
        self._lows14.append(low)
        if len(self._highs14) < 14:
            self._stash_bar(high, low, close, volume)
            return None
        hh14 = max(self._highs14)
        ll14 = min(self._lows14)
        span = hh14 - ll14
        stoch = 0.0 if span == 0.0 else (close - ll14) / span - 0.5
        self._stoch_sma.append(stoch)
        if len(self._stoch_sma) < 2:
            self._stash_bar(high, low, close, volume)
            return None
        stoch_sma = sum(self._stoch_sma) / len(self._stoch_sma)
        self._rsi_g.update(stoch_sma)
        if not self._rsi_g.initialized:
            self._stash_bar(high, low, close, volume)
            return None
        g = self._rsi_g.value * 2.0 - 100.0

        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        self.ready = True
        return (a + b + c + d + e + f + g) / 7.0 * 2.0

    def _stash_bar(self, high: float, low: float, close: float, volume: float) -> None:
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close


class OrionSignalDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    super_smooth_strength: PositiveInt = 10
    pyramid_orders: PositiveInt = 10
    percent_exit: PositiveFloat = 2.0
    percent_drop: PositiveFloat = 2.0
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class OrionSignalDcaLong(Strategy):
    """Orion composite signal DCA long with pivot entry and profit exit.

    FMZ index 4914 (Orion-Trading-Strategy.md). Default executable mode is DCA long:
    enter on bullish Orion-signal pivot, add on 2% dips up to pyramid orders, exit
    at averaged 2% profit target with bearish pivot. Composite MACD/WPR/RSI blend
    HMA-smoothed per Pine ``f_output_signal``.     Source ``period: 3m`` →
    ``3-MINUTE-LAST-EXTERNAL``.

    2026-08-20: DCA add cap uses ``trade_count <= pyramid_orders`` to match Pine
    ``tradeCount <= i_pyramid`` (initial entry plus up to ``pyramid_orders`` adds).
    """

    def __init__(self, config: OrionSignalDcaLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._composite = _OrionComposite()
        self._hma = HullMovingAverage(int(config.super_smooth_strength))
        self._osc_history: deque[float] = deque(maxlen=3)
        self._in_trade = False
        self._entry_price = 0.0
        self._exit_price = 0.0
        self._trade_count = 0
        self._money_in_trade = 0.0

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
        close = bar.close.as_double()
        bull_pivot, bear_pivot = signals
        drop_pct = float(self.config.percent_drop) / 100.0
        profit_pct = float(self.config.percent_exit) / 100.0
        if bull_pivot:
            if not self._in_trade:
                self._enter(close)
                self._entry_price = close
                self._money_in_trade = close
                self._exit_price = self._entry_price + self._entry_price * profit_pct
                self._in_trade = True
                self._trade_count = 1
            elif (
                self._in_trade
                and close <= self._entry_price - self._entry_price * drop_pct
                and self._trade_count <= int(self.config.pyramid_orders)
            ):
                self._trade_count += 1
                self._entry_price = close
                self._money_in_trade += close
                avg_cost = self._money_in_trade / self._trade_count
                self._exit_price = avg_cost + avg_cost * profit_pct
                self._enter(close)
        if (
            self._in_trade
            and close >= self._exit_price
            and bear_pivot
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_trade_state()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        raw = self._composite.update(high, low, close, volume)
        if raw is None:
            return None
        self._hma.update_raw(raw)
        if not self._hma.initialized:
            return None
        osc = float(self._hma.value)
        bull_pivot = bear_pivot = False
        if len(self._osc_history) == 2:
            o0, o1 = self._osc_history[-2], self._osc_history[-1]
            bull_pivot = osc > o1 and o1 <= o0
            bear_pivot = osc <= o1 and o1 >= o0
        self._osc_history.append(osc)
        if not trade or len(self._osc_history) < 3:
            return None
        return bull_pivot, bear_pivot

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _reset_trade_state(self) -> None:
        self._in_trade = False
        self._entry_price = 0.0
        self._exit_price = 0.0
        self._trade_count = 0
        self._money_in_trade = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._composite = _OrionComposite()
        self._hma.reset()
        self._osc_history.clear()
        self._reset_trade_state()
