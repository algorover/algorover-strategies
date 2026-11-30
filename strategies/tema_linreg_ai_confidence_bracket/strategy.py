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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tema-linreg-ai-confidence-bracket"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _linreg(values: list[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return values[0]
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    ss_xx = sum((i - x_mean) ** 2 for i in range(n))
    if ss_xx == 0.0:
        return values[-1]
    ss_xy = sum((i - x_mean) * (values[i] - y_mean) for i in range(n))
    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1)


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


class _MacdSmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = deque(maxlen=fast)
        self._slow = deque(maxlen=slow)
        self._macd_hist: deque[float] = deque(maxlen=signal)
        self.macd = 0.0
        self.signal = 0.0
        self.hist = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._fast.append(close)
        self._slow.append(close)
        if len(self._fast) < self._fast.maxlen or len(self._slow) < self._slow.maxlen:
            return
        fast_ma = sum(self._fast) / len(self._fast)
        slow_ma = sum(self._slow) / len(self._slow)
        self.macd = fast_ma - slow_ma
        self._macd_hist.append(self.macd)
        if len(self._macd_hist) < self._macd_hist.maxlen:
            return
        self.signal = sum(self._macd_hist) / len(self._macd_hist)
        self.hist = self.macd - self.signal
        self.initialized = True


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


class TemaLinregAiConfidenceBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tema_length: PositiveInt = 20
    kama_length: PositiveInt = 10
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 75.0
    rsi_oversold: PositiveFloat = 25.0
    atr_length: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 2.0
    risk_reward_ratio: PositiveInt = 4
    volume_sma_period: PositiveInt = 20
    volume_threshold: PositiveFloat = 2.0
    ai_hist_lookback: PositiveInt = 50
    ai_threshold: float = 0.6
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TemaLinregAiConfidenceBracket(Strategy):
    """TEMA vs linear-regression cross with simulated AI score and ATR brackets.

    FMZ index 3918 (Multi-Indicator-Dynamic-Adaptive-Quantitative-Trading-Strategy.md).
    Long on linreg crossing above triple EMA with MACD, RSI, volume surge and AI
    confidence filter; short mirror. ATR stop and risk-reward take profit per Pine.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source ATR stop and risk-reward target stay anchored at the signal close and are
    recorded only when an opening order is actually submitted; a hit cancels open orders
    and latches reduce-only closes until flat with nothing pending (no entry on that
    bar). A position without recorded bracket state (for example after a restart, since
    the ATR distance is not a preset distance) or without a strategy record is closed the
    same way. A flip closes first and opens only after ``on_position_closed`` proves the
    account flat with nothing pending.
    """

    def __init__(self, config: TemaLinregAiConfidenceBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float | None] | None = None
        self._tema_e1: float | None = None
        self._tema_e2: float | None = None
        self._tema_e3: float | None = None
        self._prev_kama: float | None = None
        self._prev_tema: float | None = None
        self._linreg_closes: deque[float] = deque(maxlen=int(config.kama_length))
        self._macd = _MacdSmaSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._vol_sma: deque[float] = deque(maxlen=int(config.volume_sma_period))
        self._hist_peak: deque[float] = deque(maxlen=int(config.ai_hist_lookback))
        self._vol_stop = 0.0
        self._take_profit = 0.0

    def _tema(self, close: float) -> float | None:
        period = int(self.config.tema_length)
        self._tema_e1 = _ema_next(self._tema_e1, close, period)
        if self._tema_e1 is None:
            return None
        self._tema_e2 = _ema_next(self._tema_e2, self._tema_e1, period)
        if self._tema_e2 is None:
            return None
        self._tema_e3 = _ema_next(self._tema_e3, self._tema_e2, period)
        return self._tema_e3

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Source brackets use the state recorded before this bar's indicator update.
        risk_exit = in_position and self._bracket_hit(is_long, high, low)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                self._clear_brackets()
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        atr_val = self._atr.value
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, atr_val)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, atr_val)

    def _ai_confidence(self, volume: float, avg_vol: float) -> float | None:
        if not self._macd.initialized or avg_vol <= 0.0:
            return None
        hist = self._macd.hist
        self._hist_peak.append(hist)
        if len(self._hist_peak) < self._hist_peak.maxlen:
            return None
        peak = max(self._hist_peak)
        hist_norm = (hist / peak) if peak != 0.0 else 0.0
        rsi_norm = (self._rsi.value - 50.0) / 50.0
        vol_norm = volume / avg_vol - 1.0
        return (hist_norm + rsi_norm + vol_norm) / 3.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        tema = self._tema(close)
        self._linreg_closes.append(close)
        if tema is None or len(self._linreg_closes) < self._linreg_closes.maxlen:
            return None
        kama = _linreg(list(self._linreg_closes))
        self._macd.update(close)
        self._rsi.update(close)
        self._atr.update(high, low, close)
        self._vol_sma.append(volume)
        if not (
            self._macd.initialized
            and self._rsi.initialized
            and len(self._vol_sma) == self._vol_sma.maxlen
        ):
            return None
        avg_vol = sum(self._vol_sma) / len(self._vol_sma)
        ai_sig = self._ai_confidence(volume, avg_vol)
        if ai_sig is None or self._prev_kama is None or self._prev_tema is None:
            self._prev_kama = kama
            self._prev_tema = tema
            return None
        high_conf = ai_sig > float(self.config.ai_threshold)
        vol_ok = volume > avg_vol * float(self.config.volume_threshold)
        long_sig = (
            _crossed_over(self._prev_kama, self._prev_tema, kama, tema)
            and self._macd.macd > self._macd.signal
            and self._rsi.value > float(self.config.rsi_oversold)
            and vol_ok
            and high_conf
        )
        short_sig = (
            _crossed_under(self._prev_kama, self._prev_tema, kama, tema)
            and self._macd.macd < self._macd.signal
            and self._rsi.value < float(self.config.rsi_overbought)
            and vol_ok
            and high_conf
        )
        self._prev_kama = kama
        self._prev_tema = tema
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, long: bool, atr: float) -> None:
        mult = float(self.config.stop_atr_multiplier)
        rr = float(self.config.risk_reward_ratio)
        if long:
            stop = entry - atr * mult
            self._vol_stop = stop
            self._take_profit = entry + (entry - stop) * rr
        else:
            stop = entry + atr * mult
            self._vol_stop = stop
            self._take_profit = entry - (stop - entry) * rr

    def _bracket_hit(self, is_long: bool, high: float, low: float) -> bool:
        if self._fill_price() is None or self._vol_stop <= 0.0:
            # No strategy position record, or no recorded ATR bracket (e.g. after a
            # restart): exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._vol_stop or high >= self._take_profit
        return high >= self._vol_stop or low <= self._take_profit

    def _clear_brackets(self) -> None:
        self._vol_stop = 0.0
        self._take_profit = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr: float | None) -> bool:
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
        # Source brackets are anchored at the signal-bar close.
        if atr is not None:
            self._set_brackets(entry=price, long=side == OrderSide.BUY, atr=atr)
        else:
            self._clear_brackets()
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None


    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tema_e1 = self._tema_e2 = self._tema_e3 = None
        self._prev_kama = self._prev_tema = None
        self._linreg_closes.clear()
        self._vol_sma.clear()
        self._hist_peak.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
