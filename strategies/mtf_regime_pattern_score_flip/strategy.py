from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_equity, account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, price: float) -> float | None:
        if self._previous is None:
            self._previous = price
            return None
        change = price - self._previous
        self._previous = price
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None:
            self._average_gain = gain
            self._average_loss = loss
            return None
        self._average_gain = _rma_step(self._average_gain, gain, self.period)
        self._average_loss = _rma_step(self._average_loss, loss, self.period)
        if self._average_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous = None
        self._average_gain = None
        self._average_loss = None


STRATEGY_SLUG = "mtf-regime-pattern-score-flip"


class MtfRegimePatternScoreFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    fast_ma_length: PositiveInt = 9
    slow_ma_length: PositiveInt = 34
    ma_strength_threshold: PositiveFloat = 0.5
    adx_length: PositiveInt = 14
    bb_length: PositiveInt = 20
    bb_width_avg_length: PositiveInt = 50
    atr_avg_length: PositiveInt = 50
    swing_length: PositiveInt = 5
    range_lookback: PositiveInt = 20
    volume_avg_length: PositiveInt = 20
    score_threshold: PositiveFloat = 1.0
    max_daily_drawdown_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfRegimePatternScoreFlip(Strategy):
    """Regime-aware multi-factor score flip with ATR bracket and trail.

    FMZ index 4078 (Multi-Timeframe-Adaptive-Market-Regime-Quantitative-Trading-Strategy.md).
    2026-08-18 review: double_top pattern now checks high[2] > high[3] like Pine.
    Executable Pine: bull/bear score from candle patterns plus trend/RSI/MACD/volume/HTF filters;
    entries when score >= 1.0; ATR swing stop and 2R limit with trailing ratchet. HTF daily RSI/MACD
    lagged one bar. Futures contract sizing replaced with ``notional_fraction``. Source ``period: 1m``
    → ``1-MINUTE-LAST-EXTERNAL``; HTF ``D`` → ``1-DAY-LAST-EXTERNAL``. Dashboard/plot omitted.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction``
    0.3 at leverage 1 replaces the source ``notional_fraction`` 0.3). An opposite
    score closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The ATR
    swing stop / 2R limit is armed only once the entry is submitted; a hit cancels open
    orders and latches reduce-only closing until flat with nothing pending. The ATR
    distance is not a preset constant, so a position without armed bracket state
    (restart, or no strategy position record) is closed through the same latch. The
    drawdown pause reads Runtime current equity (``account_equity``, including open
    profit like Pine ``strategy.equity``) instead of the wallet balance.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch, restart protection, Runtime equity for the drawdown pause.
    """

    def __init__(self, config: MtfRegimePatternScoreFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier (the ATR stop distance) must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ma_fast = ExponentialMovingAverage(int(config.fast_ma_length))
        self._ma_slow = ExponentialMovingAverage(int(config.slow_ma_length))
        self._atr = AverageTrueRange(int(config.atr_period))
        self._atr_values: deque[float] = deque(maxlen=int(config.atr_avg_length))
        self._bb_widths: deque[float] = deque(maxlen=int(config.bb_width_avg_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._highs: deque[float] = deque(maxlen=int(config.range_lookback) + 5)
        self._lows: deque[float] = deque(maxlen=int(config.range_lookback) + 5)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_avg_length) + 5)
        self._swing_lows: deque[float] = deque(maxlen=int(config.swing_length))
        self._swing_highs: deque[float] = deque(maxlen=int(config.swing_length))
        self._rsi = WilderRsi(14)
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._htf_rsi = WilderRsi(14)
        self._htf_macd_fast = ExponentialMovingAverage(12)
        self._htf_macd_slow = ExponentialMovingAverage(26)
        self._htf_macd_signal = ExponentialMovingAverage(9)
        self._htf_rsi_lag = 50.0
        self._htf_macd_line_lag = 0.0
        self._htf_macd_signal_lag = 0.0
        self._htf_ready = False
        self._prev_high = self._prev_low = self._prev_close = None
        self._tr_rma = self._plus_rma = self._minus_rma = self._adx_rma = None
        self._prev_open = self._prev_close_bar = self._prev2_open = self._prev2_close = None
        self._prev_high_bar = self._prev_low_bar = None
        self._prev2_high = self._prev2_low = None
        self._prev3_low = None
        self._prev3_high = None
        self._max_equity = 0.0
        self._trail_stop_long = 0.0
        self._trail_stop_short = 0.0
        self._long_stop_price = 0.0
        self._long_limit_price = 0.0
        self._short_stop_price = 0.0
        self._short_limit_price = 0.0
        self._armed_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and not self._has_strategy_brackets(is_long)

        if is_long and not exit_hit:
            if low <= self._long_stop_price or high >= self._long_limit_price:
                exit_hit = True
            elif close > self._long_limit_price * 0.5:
                self._trail_stop_long = max(
                    self._trail_stop_long,
                    close - float(self._atr.value) * float(self.config.atr_multiplier),
                )
                self._long_stop_price = max(self._long_stop_price, self._trail_stop_long)

        if is_short and not exit_hit:
            if high >= self._short_stop_price or low <= self._short_limit_price:
                exit_hit = True
            elif close < self._short_limit_price * 0.5:
                self._trail_stop_short = min(
                    self._trail_stop_short,
                    close + float(self._atr.value) * float(self.config.atr_multiplier),
                )
                self._short_stop_price = min(self._short_stop_price, self._trail_stop_short)

        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if state is None or self._has_pending():
            return

        if state["long"] and not is_long:
            side = OrderSide.BUY
            atr = float(self._atr.value)
            swing = min(self._swing_lows) if self._swing_lows else low
            stop = swing - float(self.config.atr_multiplier) * atr
            limit = close + (close - stop) * 2.0
        elif state["short"] and not is_short:
            side = OrderSide.SELL
            atr = float(self._atr.value)
            swing = max(self._swing_highs) if self._swing_highs else high
            stop = swing + float(self.config.atr_multiplier) * atr
            limit = close - (stop - close) * 2.0
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop, limit)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, stop, limit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_brackets()
        if self._deferred_entry is None:
            return
        side, price, stop, limit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop, limit)

    def _has_strategy_brackets(self, is_long: bool) -> bool:
        """True when this strategy armed the bracket for the side it actually holds."""
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._armed_side != side:
            return False
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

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
        self._reset_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_htf(self, close: float) -> None:
        rsi = self._htf_rsi.update(close)
        self._htf_macd_fast.update_raw(close)
        self._htf_macd_slow.update_raw(close)
        if not self._htf_macd_fast.initialized or not self._htf_macd_slow.initialized:
            return
        macd_line = float(self._htf_macd_fast.value) - float(self._htf_macd_slow.value)
        self._htf_macd_signal.update_raw(macd_line)
        if rsi is None or not self._htf_macd_signal.initialized:
            return
        if self._htf_ready:
            self._htf_rsi_lag = rsi
            self._htf_macd_line_lag = macd_line
            self._htf_macd_signal_lag = float(self._htf_macd_signal.value)
        else:
            self._htf_ready = True

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        adx_val = self._update_adx(high, low, close)
        self._ma_fast.update_raw(close)
        self._ma_slow.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not self._ma_fast.initialized or not self._ma_slow.initialized or not self._atr.initialized:
            self._store_bar_history(open_, high, low, close, volume)
            return None
        if adx_val is None:
            self._store_bar_history(open_, high, low, close, volume)
            return None

        atr_val = float(self._atr.value)
        self._atr_values.append(atr_val)
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._swing_lows.append(low)
        self._swing_highs.append(high)

        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            self._store_bar_history(open_, high, low, close, volume)
            return None

        closes = list(self._closes)
        basis = sum(closes[-bb_len:]) / bb_len
        dev = sqrt(sum((x - basis) ** 2 for x in closes[-bb_len:]) / bb_len)
        bb_upper = basis + 2.0 * dev
        bb_lower = basis - 2.0 * dev
        bb_width = (bb_upper - bb_lower) / basis if basis else 0.0
        self._bb_widths.append(bb_width)
        bb_width_avg = sum(self._bb_widths) / len(self._bb_widths) if self._bb_widths else bb_width
        atr_avg = sum(self._atr_values) / len(self._atr_values) if self._atr_values else atr_val

        ma_fast = float(self._ma_fast.value)
        ma_slow = float(self._ma_slow.value)
        rsi_val = self._rsi.update(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if rsi_val is None or not self._macd_fast.initialized or not self._macd_slow.initialized:
            self._store_bar_history(open_, high, low, close, volume)
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized or not self._htf_ready:
            self._store_bar_history(open_, high, low, close, volume)
            return None
        macd_signal = float(self._macd_signal.value)

        htf_trend_bull = self._htf_macd_line_lag > self._htf_macd_signal_lag and self._htf_rsi_lag > 50.0
        htf_trend_bear = self._htf_macd_line_lag < self._htf_macd_signal_lag and self._htf_rsi_lag < 50.0
        is_trending = (
            adx_val > 20.0
            and abs(ma_fast - ma_slow) > atr_val * 0.3
            and htf_trend_bull
        ) or htf_trend_bear
        range_high = max(list(self._highs)[-int(self.config.range_lookback) :])
        range_low = min(list(self._lows)[-int(self.config.range_lookback) :])
        range_ratio = (range_high - range_low) / close if close else 0.0
        is_range = adx_val < 25.0 and range_ratio < 0.03 and not htf_trend_bull and not htf_trend_bear
        is_volatile = bb_width > bb_width_avg * 1.5 and atr_val > atr_avg * 1.2 and (
            self._htf_rsi_lag > 70.0 or self._htf_rsi_lag < 30.0
        )
        is_quiet = bb_width < bb_width_avg * 0.8 and atr_val < atr_avg * 0.9
        regime = 1 if is_trending else 2 if is_range else 3 if is_volatile else 4 if is_quiet else 5

        vol_avg = sum(list(self._volumes)[-int(self.config.volume_avg_length) :]) / min(
            len(self._volumes),
            int(self.config.volume_avg_length),
        )
        vol_spike = volume > vol_avg * 1.5
        recent_low = min(list(self._lows)[-int(self.config.range_lookback) :])
        recent_high = max(list(self._highs)[-int(self.config.range_lookback) :])
        near_support = low <= recent_low * 1.01
        near_resistance = high >= recent_high * 0.99

        patterns = self._patterns(open_, high, low, close, regime, near_support, near_resistance, vol_spike)
        bull_signal, bear_signal = patterns
        trend_bull = ma_fast > ma_slow
        trend_bear = ma_fast < ma_slow
        htf_bull_confirm = htf_trend_bull and self._htf_rsi_lag < 70.0
        htf_bear_confirm = htf_trend_bear and self._htf_rsi_lag > 30.0
        vol_expansion = atr_val > atr_avg * 1.2
        bull_score = bull_signal + (0.2 if trend_bull else 0.0) + (0.15 if rsi_val < 30.0 else 0.0)
        bull_score += (0.15 if macd_line > macd_signal else 0.0) + (0.1 if vol_expansion else 0.0)
        bull_score += 0.2 if htf_bull_confirm else 0.0
        bear_score = bear_signal + (0.2 if trend_bear else 0.0) + (0.15 if rsi_val > 70.0 else 0.0)
        bear_score += (0.15 if macd_line < macd_signal else 0.0) + (0.1 if vol_expansion else 0.0)
        bear_score += 0.2 if htf_bear_confirm else 0.0

        equity = 0.0
        if self.portfolio is not None and self.instrument is not None:
            try:
                equity = account_equity(
                    self.portfolio,
                    currency=self.instrument.settlement_currency,
                    venue=self.config.instrument_id.venue,
                )
            except (OrderSizingError, ArithmeticError, AttributeError, TypeError, ValueError):
                equity = 0.0
        if equity > self._max_equity:
            self._max_equity = equity
        drawdown = (self._max_equity - equity) / self._max_equity if self._max_equity > 0.0 else 0.0
        pause = drawdown > float(self.config.max_daily_drawdown_pct) if trade else False

        self._store_bar_history(open_, high, low, close, volume)
        threshold = float(self.config.score_threshold)
        return {
            "long": bull_score >= threshold and not pause,
            "short": bear_score >= threshold and not pause,
        }

    def _patterns(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        regime: int,
        near_support: bool,
        near_resistance: bool,
        vol_spike: bool,
    ) -> tuple[float, float]:
        bull = bear = 0.0
        if self._prev_open is None or self._prev_close_bar is None:
            return bull, bear
        p_o, p_c = self._prev_open, self._prev_close_bar
        p_h = self._prev_high_bar or high
        p_l = self._prev_low_bar or low
        body = abs(open_ - close)
        rng = high - low
        if (
            p_c < p_o
            and close > open_
            and close > p_o
            and open_ < p_c
            and near_support
            and vol_spike
        ):
            bull += 0.5
        if rng > 0.0 and rng > 3.0 * body and (close - low) / (0.001 + rng) > 0.6 and near_support and vol_spike:
            bull += 0.4 if regime == 2 else 0.2
        if (
            self._prev2_open is not None
            and self._prev2_close is not None
            and self._prev2_open > self._prev2_close
            and abs(p_c - p_o) < 0.2 * (p_h - p_l)
            and close > open_
            and close > (self._prev2_open + self._prev2_close) / 2.0
            and near_support
            and vol_spike
        ):
            bull += 0.2
        if (
            p_c < p_o
            and close > open_
            and close > (p_o + p_c) / 2.0
            and open_ < p_c
            and near_support
            and vol_spike
        ):
            bull += 0.2
        if (
            self._prev3_low is not None
            and low < p_l
            and p_l > self._prev2_low
            and self._prev2_low is not None
            and self._prev2_low < self._prev3_low
            and close > open_
            and near_support
            and vol_spike
        ):
            bull += 0.3 if regime == 3 else 0.15

        if (
            p_c > p_o
            and close < open_
            and close < p_o
            and open_ > p_c
            and near_resistance
            and vol_spike
        ):
            bear += 0.5
        if rng > 0.0 and rng > 3.0 * body and (high - close) / (0.001 + rng) > 0.6 and near_resistance and vol_spike:
            bear += 0.4 if regime == 2 else 0.2
        if (
            self._prev2_open is not None
            and self._prev2_close is not None
            and self._prev2_open < self._prev2_close
            and abs(p_c - p_o) < 0.2 * (p_h - p_l)
            and close < open_
            and close < (self._prev2_open + self._prev2_close) / 2.0
            and near_resistance
            and vol_spike
        ):
            bear += 0.2
        if (
            p_c > p_o
            and close < open_
            and close < (p_o + p_c) / 2.0
            and open_ > p_c
            and near_resistance
            and vol_spike
        ):
            bear += 0.2
        if (
            self._prev3_high is not None
            and high > p_h
            and p_h < self._prev2_high
            and self._prev2_high is not None
            and self._prev2_high > self._prev3_high
            and close < open_
            and near_resistance
            and vol_spike
        ):
            bear += 0.3 if regime == 3 else 0.15
        return bull, bear

    def _store_bar_history(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> None:
        self._prev3_low = self._prev2_low
        self._prev3_high = self._prev2_high
        self._prev2_high = self._prev_high_bar
        self._prev2_low = self._prev_low_bar
        self._prev2_open = self._prev_open
        self._prev2_close = self._prev_close_bar
        self._prev_open = open_
        self._prev_close_bar = close
        self._prev_high_bar = high
        self._prev_low_bar = low

    def _update_adx(self, high: float, low: float, close: float) -> float | None:
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if prev_high is None or prev_low is None or prev_close is None:
            return None
        up = high - prev_high
        down = prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        period = int(self.config.adx_length)
        self._tr_rma = _rma_step(self._tr_rma, tr, period)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, period)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, period)
        if self._tr_rma is None or self._tr_rma == 0.0:
            return None
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        self._adx_rma = _rma_step(self._adx_rma, dx, period)
        return self._adx_rma

    def _reset_brackets(self) -> None:
        self._armed_side = None
        self._long_stop_price = 0.0
        self._long_limit_price = 0.0
        self._short_stop_price = 0.0
        self._short_limit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, limit: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._armed_side = side
        if side == OrderSide.BUY:
            self._long_stop_price = stop
            self._long_limit_price = limit
            self._trail_stop_long = stop
        else:
            self._short_stop_price = stop
            self._short_limit_price = limit
            self._trail_stop_short = stop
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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._ma_fast.reset()
        self._ma_slow.reset()
        self._atr.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._htf_rsi.reset()
        self._htf_macd_fast.reset()
        self._htf_macd_slow.reset()
        self._htf_macd_signal.reset()
        self._atr_values.clear()
        self._bb_widths.clear()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._swing_lows.clear()
        self._swing_highs.clear()
        self._htf_ready = False
        self._prev_high = self._prev_low = self._prev_close = None
        self._tr_rma = self._plus_rma = self._minus_rma = self._adx_rma = None
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
