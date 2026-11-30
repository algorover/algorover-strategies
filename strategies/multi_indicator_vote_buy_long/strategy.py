from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-vote-buy-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


def _linreg(values: deque[float], offset: int = 0) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    seq = list(values)
    sum_x = sum(range(n))
    sum_y = sum(seq)
    sum_xy = sum(i * seq[i] for i in range(n))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0.0:
        return seq[-1]
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * (n - 1 - offset)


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
            self._highs.append(high)
            self._lows.append(low)
            self._closes.append(close)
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
                sar = min(sar, self._lows[-1], low)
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
                sar = max(sar, self._highs[-1], high)
        self.value = sar
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        return self.value


class MultiIndicatorVoteBuyLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    min_conditions: PositiveInt = 2
    ma_fast_length: PositiveInt = 50
    ma_slow_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    fib_lookback: PositiveInt = 260
    volume_avg_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 280
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiIndicatorVoteBuyLong(Strategy):
    """Count-based multi-indicator buy gate with long-only entry.

    FMZ index 4152 (Multi-Dimensional-Technical-Indicator-Cross-Confirmation-Buy-Signal-Optimization-Strategy.md).
    Pine counts nine conditions (MA golden cross, RSI rebound, MACD cross, stochastic cross,
    fib proximity, PSAR below price, ADX/DMI, volume surge, reversal candles) and enters
    long when count >= ``min_conditions``. No exit in Pine. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). Pine has no exit, so ``stop_loss_pct`` closes the
    long when a completed daily low breaches that distance from the actual average
    entry (also after a restart); a net position without a strategy position record is
    closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MultiIndicatorVoteBuyLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma_fast = SimpleMovingAverage(int(config.ma_fast_length))
        self._ma_slow = SimpleMovingAverage(int(config.ma_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._volume_sma = SimpleMovingAverage(int(config.volume_avg_length))
        self._psar = _ParabolicSar(0.02, 0.02, 0.2)
        fib_len = int(config.fib_lookback)
        self._highs: deque[float] = deque(maxlen=fib_len)
        self._lows: deque[float] = deque(maxlen=fib_len)
        self._stoch_hlc: deque[tuple[float, float, float]] = deque(maxlen=14)
        self._stoch_raw: deque[float] = deque(maxlen=3)
        self._stoch_k_hist: deque[float] = deque(maxlen=3)
        self._ohlc: deque[tuple[float, float, float, float]] = deque(maxlen=3)
        self._prev_ma_fast: float | None = None
        self._prev_ma_slow: float | None = None
        self._prev_rsi: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._prev_adx: float | None = None
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_sig = self._advance(bar=bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if buy_sig is None or self._has_pending():
            return
        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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

    def _advance(self, *, bar: Bar, trade: bool) -> bool | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._ma_fast.update_raw(close)
        self._ma_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._volume_sma.update_raw(volume)
        self._highs.append(high)
        self._lows.append(low)
        self._stoch_hlc.append((high, low, close))
        self._ohlc.append((open_px, high, low, close))

        if (
            not self._ma_fast.initialized
            or not self._ma_slow.initialized
            or not self._rsi.initialized
            or not self._macd_fast.initialized
            or not self._macd_slow.initialized
            or len(self._highs) < int(self.config.fib_lookback)
        ):
            self._stash_indicators(close, high, low)
            return None

        macd_line = self._macd_fast.value - self._macd_slow.value
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._stash_indicators(close, high, low, macd_line=macd_line)
            return None

        signal_line = self._macd_signal.value
        rsi_val = self._rsi.value
        k_val, d_val = self._stoch_kd()
        if k_val is None or d_val is None:
            self._stash_indicators(close, high, low, macd_line=macd_line, signal_line=signal_line, rsi_val=rsi_val)
            return None

        adx_val = self._adx(high, low, close)
        if adx_val is None:
            self._stash_indicators(
                close,
                high,
                low,
                macd_line=macd_line,
                signal_line=signal_line,
                rsi_val=rsi_val,
                k_val=k_val,
                d_val=d_val,
            )
            return None

        psar_val = self._psar.update(high, low, close)
        if psar_val is None:
            self._stash_indicators(
                close,
                high,
                low,
                macd_line=macd_line,
                signal_line=signal_line,
                rsi_val=rsi_val,
                k_val=k_val,
                d_val=d_val,
                adx_val=adx_val,
            )
            return None

        swing_high = max(self._highs)
        swing_low = min(self._lows)
        span = swing_high - swing_low
        fib382 = swing_high - 0.382 * span
        fib50 = swing_high - 0.5 * span
        fib618 = swing_high - 0.618 * span
        band = 0.01 * close

        prev_ma_fast = self._prev_ma_fast
        prev_ma_slow = self._prev_ma_slow
        prev_rsi = self._prev_rsi
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        prev_k = self._prev_k
        prev_d = self._prev_d
        prev_adx = self._prev_adx

        count = 0
        if prev_ma_fast is not None and prev_ma_slow is not None:
            if _crossed_over(prev_ma_fast, prev_ma_slow, self._ma_fast.value, self._ma_slow.value):
                count += 1
        if prev_rsi is not None and rsi_val < 40.0 and rsi_val > prev_rsi:
            count += 1
        if prev_macd is not None and prev_signal is not None:
            if _crossed_over(prev_macd, prev_signal, macd_line, signal_line):
                count += 1
        if prev_k is not None and prev_d is not None:
            if _crossed_over(prev_k, prev_d, k_val, d_val) and prev_k < 30.0:
                count += 1
        within_fib = (
            (close >= fib382 - band and close <= fib382 + band)
            or (close >= fib50 - band and close <= fib50 + band)
            or (close >= fib618 - band and close <= fib618 + band)
        )
        if within_fib and close > open_px:
            count += 1
        if psar_val < close:
            count += 1
        di_plus = 100.0 * self._plus_rma / self._tr_rma if self._tr_rma else 0.0
        di_minus = 100.0 * self._minus_rma / self._tr_rma if self._tr_rma else 0.0
        if prev_adx is not None and adx_val > 15.0 and adx_val > prev_adx and di_plus > di_minus:
            count += 1
        avg_vol = self._volume_sma.value
        if close > open_px and avg_vol is not None and volume > avg_vol:
            count += 1
        if self._reversal_pattern():
            count += 1

        buy_sig = False
        if trade:
            buy_sig = count >= int(self.config.min_conditions)

        self._stash_indicators(
            close,
            high,
            low,
            macd_line=macd_line,
            signal_line=signal_line,
            rsi_val=rsi_val,
            k_val=k_val,
            d_val=d_val,
            adx_val=adx_val,
        )
        return buy_sig

    def _stoch_kd(self) -> tuple[float | None, float | None]:
        if len(self._stoch_hlc) < 14:
            return None, None
        highs = [x[0] for x in self._stoch_hlc]
        lows = [x[1] for x in self._stoch_hlc]
        closes = [x[2] for x in self._stoch_hlc]
        hh = max(highs)
        ll = min(lows)
        if hh == ll:
            raw = 50.0
        else:
            raw = 100.0 * (closes[-1] - ll) / (hh - ll)
        self._stoch_raw.append(raw)
        if len(self._stoch_raw) < 3:
            return None, None
        k_val = sum(self._stoch_raw) / len(self._stoch_raw)
        self._stoch_k_hist.append(k_val)
        if len(self._stoch_k_hist) < 3:
            return None, None
        d_val = sum(self._stoch_k_hist) / len(self._stoch_k_hist)
        return k_val, d_val

    def _adx(self, high: float, low: float, close: float) -> float | None:
        prev_close = self._prev_close
        prev_high = self._prev_high
        prev_low = self._prev_low
        if prev_close is None or prev_high is None or prev_low is None:
            return None
        up = high - prev_high
        down = prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        period = 14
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

    def _reversal_pattern(self) -> bool:
        if len(self._ohlc) < 3:
            return False
        o0, h0, l0, c0 = self._ohlc[-1]
        body = abs(c0 - o0)
        if body <= 0.0:
            return False
        is_hammer = c0 > o0 and (h0 - c0) <= body and (o0 - l0) >= 1.5 * body
        is_inv_hammer = c0 > o0 and (h0 - c0) >= 1.5 * body and (o0 - l0) <= body
        o2, _, _, c2 = self._ohlc[-3]
        o1, _, _, c1 = self._ohlc[-2]
        is_morning = (
            c2 < o2
            and abs(c1 - o1) < abs(o2 - c2) * 0.75
            and c0 > o0
            and c0 > c1
            and o1 < c2
        )
        return is_hammer or is_inv_hammer or is_morning

    def _stash_indicators(
        self,
        close: float,
        high: float,
        low: float,
        *,
        macd_line: float | None = None,
        signal_line: float | None = None,
        rsi_val: float | None = None,
        k_val: float | None = None,
        d_val: float | None = None,
        adx_val: float | None = None,
    ) -> None:
        if self._ma_fast.initialized:
            self._prev_ma_fast = self._ma_fast.value
        if self._ma_slow.initialized:
            self._prev_ma_slow = self._ma_slow.value
        if rsi_val is not None:
            self._prev_rsi = rsi_val
        if macd_line is not None:
            self._prev_macd = macd_line
        if signal_line is not None:
            self._prev_signal = signal_line
        if k_val is not None:
            self._prev_k = k_val
        if d_val is not None:
            self._prev_d = d_val
        if adx_val is not None:
            self._prev_adx = adx_val
        self._prev_close = close
        self._prev_high = high
        self._prev_low = low

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        """Clear V3 exit state; indicator state is rebuilt from history on start."""
        self._exit_pending = False
