from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


STRATEGY_SLUG = "sma-macd-stoch-adx-stdev-bracket-flip"


class SmaMacdStochAdxStdevBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_length: PositiveInt = 5
    long_sma_length: PositiveInt = 13
    sma200_length: PositiveInt = 200
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stoch_k_length: PositiveInt = 14
    stoch_d_length: PositiveInt = 3
    adx_length: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    volatility_lookback: PositiveInt = 20
    vol_sl_mult: PositiveFloat = 2.0
    vol_tp_mult: PositiveFloat = 2.0
    sma200_rising_bars: PositiveInt = 5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaMacdStochAdxStdevBracketFlip(Strategy):
    """SMA stack with MACD, stochastic, ADX and stdev brackets.

    FMZ index 4154 (Multi-Dimensional-Short-Term-Trend-Predictor-Technical-Analysis-and-Volatility-Adaptive-Trading-Strategy.md).
    Long when ``ta.rising(sma200,5)`` and SMA/MACD/stoch/ADX alignment; short symmetric on
    falling SMA200. Brackets use ``ta.stdev(close,20)`` multiples at entry (high/low anchor).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Flat-only entries per Pine ``currentPosition``.
    V3: managed capital-fraction sizing; latched reduce-only bracket exits rebuilt from the
    actual average entry after a restart.
    """

    def __init__(self, config: SmaMacdStochAdxStdevBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = max(
            int(config.sma200_length),
            int(config.volatility_lookback),
            int(config.stoch_k_length),
            int(config.macd_slow),
        ) + int(config.sma200_rising_bars) + 5
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=int(config.stoch_k_length) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.stoch_k_length) + 2)
        self._sma200_hist: deque[float] = deque(maxlen=int(config.sma200_rising_bars) + 2)
        self._stoch_k_hist: deque[float] = deque(maxlen=int(config.stoch_d_length) + 2)
        self._sma_short = SimpleMovingAverage(int(config.short_sma_length))
        self._sma_long = SimpleMovingAverage(int(config.long_sma_length))
        self._sma200 = SimpleMovingAverage(int(config.sma200_length))
        self._ema_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._macd_line = 0.0
        self._di_plus = 0.0
        self._di_minus = 0.0
        self._vol_stop = 0.0
        self._vol_take = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)

        bracket_exit = False
        if in_position and not self._exit_pending:
            if self._vol_stop <= 0.0 and not self._restore_bracket(long=is_long):
                # Restart without bracket state that cannot be rebuilt: never hold unprotected.
                bracket_exit = True
            elif is_long:
                bracket_exit = low <= self._vol_stop or high >= self._vol_take
            else:
                bracket_exit = high >= self._vol_stop or low <= self._vol_take

        signals = self._advance(bar, trade=True)
        if self._exit_pending or bracket_exit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or self._has_pending() or in_position:
            return

        if signals["long"]:
            self._arm_bracket(high=high, low=low, stdev=signals["stdev"], long=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signals["short"]:
            self._arm_bracket(high=high, low=low, stdev=signals["stdev"], long=False)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _restore_bracket(self, *, long: bool) -> bool:
        """Rebuild a missing bracket around the actual average entry with the current stdev."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        vol_len = int(self.config.volatility_lookback)
        if not positions or len(self._closes) < vol_len:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        recent = list(self._closes)[-vol_len:]
        mean = sum(recent) / vol_len
        stdev = sqrt(sum((x - mean) ** 2 for x in recent) / vol_len)
        self._arm_bracket(high=entry, low=entry, stdev=stdev, long=long)
        return self._vol_stop > 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        self._clear_bracket()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._sma_short.update_raw(close)
        self._sma_long.update_raw(close)
        self._sma200.update_raw(close)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)

        vol_len = int(self.config.volatility_lookback)
        stoch_len = int(self.config.stoch_k_length)
        if (
            not self._sma_short.initialized
            or not self._sma_long.initialized
            or not self._sma200.initialized
            or not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or len(self._closes) < vol_len
            or len(self._highs) < stoch_len
        ):
            self._update_adx(high, low, close)
            return None

        sma_short = float(self._sma_short.value)
        sma_long = float(self._sma_long.value)
        sma200 = float(self._sma200.value)
        self._sma200_hist.append(sma200)
        macd_line = float(self._ema_fast.value) - float(self._ema_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._update_adx(high, low, close)
            return None
        signal_line = float(self._macd_signal.value)
        stoch_k = self._stoch_k(close, high, low)
        self._stoch_k_hist.append(stoch_k)
        stoch_d = (
            sum(list(self._stoch_k_hist)[-int(self.config.stoch_d_length) :])
            / int(self.config.stoch_d_length)
            if len(self._stoch_k_hist) >= int(self.config.stoch_d_length)
            else stoch_k
        )
        adx_val = self._update_adx(high, low, close)
        if adx_val is None:
            return None

        recent = list(self._closes)[-vol_len:]
        mean = sum(recent) / vol_len
        stdev = sqrt(sum((x - mean) ** 2 for x in recent) / vol_len)

        rising_bars = int(self.config.sma200_rising_bars)
        is_uptrend = (
            len(self._sma200_hist) > rising_bars
            and sma200 > self._sma200_hist[-(rising_bars + 1)]
        )
        is_downtrend = (
            len(self._sma200_hist) > rising_bars
            and sma200 < self._sma200_hist[-(rising_bars + 1)]
        )
        adx_thr = float(self.config.adx_threshold)
        short_above = (
            sma_short > sma_long
            and macd_line > signal_line
            and stoch_k > stoch_d
            and adx_val > adx_thr
            and self._di_plus > self._di_minus
        )
        short_below = (
            sma_short < sma_long
            and macd_line < signal_line
            and stoch_k < stoch_d
            and adx_val > adx_thr
            and self._di_minus > self._di_plus
        )

        if not trade:
            return None
        return {
            "long": is_uptrend and short_above,
            "short": is_downtrend and short_below,
            "stdev": stdev,
        }

    def _stoch_k(self, close: float, high: float, low: float) -> float:
        highs = list(self._highs)
        lows = list(self._lows)
        hh = max(highs)
        ll = min(lows)
        if hh <= ll:
            return 50.0
        return 100.0 * (close - ll) / (hh - ll)

    def _update_adx(self, high: float, low: float, close: float) -> float | None:
        if self._prev_high is None or self._prev_low is None or self._prev_close is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None
        up_move = high - self._prev_high
        down_move = self._prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        di_len = int(self.config.adx_length)
        adx_len = int(self.config.adx_smooth)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, di_len)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, di_len)
        self._tr_rma = _rma_step(self._tr_rma, tr, di_len)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if self._tr_rma is None or self._tr_rma == 0.0:
            return None
        self._di_plus = 100.0 * (self._plus_rma or 0.0) / self._tr_rma
        self._di_minus = 100.0 * (self._minus_rma or 0.0) / self._tr_rma
        di_sum = self._di_plus + self._di_minus
        dx = abs(self._di_plus - self._di_minus) / di_sum * 100.0 if di_sum else 0.0
        self._adx_rma = _rma_step(self._adx_rma, dx, adx_len)
        return self._adx_rma

    def _arm_bracket(self, *, high: float, low: float, stdev: float, long: bool) -> None:
        sl_mult = float(self.config.vol_sl_mult)
        tp_mult = float(self.config.vol_tp_mult)
        if long:
            anchor = high
            self._vol_stop = anchor - stdev * sl_mult
            self._vol_take = anchor + stdev * tp_mult
        else:
            anchor = low
            self._vol_stop = anchor + stdev * sl_mult
            self._vol_take = anchor - stdev * tp_mult

    def _clear_bracket(self) -> None:
        self._vol_stop = 0.0
        self._vol_take = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )
        else:
            self._clear_bracket()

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
