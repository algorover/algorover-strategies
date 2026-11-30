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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-trailing-breakout-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MultiIndicatorTrailingBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 15
    ema_slow_length: PositiveInt = 40
    sma_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    atr_sma_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    initial_stop_atr_mult: PositiveFloat = 1.2
    trail_stop_atr_mult: PositiveFloat = 0.5
    max_hold_bars: PositiveInt = 72
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiIndicatorTrailingBreakoutFlip(Strategy):
    """EMA breakout with HTF RSI/MACD confirm, ATR trail stop, and time exit.

    FMZ index 3944 (Multi-Indicator-Confirmation-Dynamic-Trailing-Breakout-Quantitative-Trading-Strategy.md).
    Long on ``crossover(close, fast EMA)`` with fast>slow, lagged 1h RSI>50, lagged MACD bullish,
    close above SMA20; short on ``crossunder(close, slow EMA)`` with fast<slow and rising ATR.
    Initial stop at 1.2×ATR, trail at 0.5×ATR, flat-only entries, max hold 72 bars.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; HTF RSI/MACD use prior bar lag on same TF.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). Entries stay flat-only. The source ATR
    initial/trailing stop is kept and latches a reduce-only close until flat with nothing
    pending. After a restart the entry stop is unknown, so a position without stop state
    (or strategy position record) is closed rather than held.
    """

    def __init__(self, config: MultiIndicatorTrailingBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._atr_hist: deque[float] = deque(maxlen=int(config.atr_sma_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._rsi_up = 0.0
        self._rsi_down = 0.0
        self._rsi_prev_close: float | None = None
        self._rsi_count = 0
        self._rsi_val = 50.0
        self._rsi_initialized = False
        self._prev_rsi_lag = 50.0
        self._prev_macd_lag = 0.0
        self._prev_signal_lag = 0.0
        self._prev_close: float | None = None
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._vol_stop = 0.0
        self._entry_bar = -1
        self._bar_idx = 0
        self._pending_atr: list[float] = []
        self._atr_val: float | None = None
        self._prev_bar_close: float | None = None
        self._exit_pending = False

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
        self._bar_idx += 1
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        signals = self._advance(bar, trade=True)
        close = bar.close.as_double()
        atr = self._atr_val
        if is_long and atr is not None and self._vol_stop > 0.0:
            self._vol_stop = max(
                self._vol_stop,
                close - float(self.config.trail_stop_atr_mult) * atr,
            )
        elif is_short and atr is not None and self._vol_stop > 0.0:
            self._vol_stop = min(
                self._vol_stop,
                close + float(self.config.trail_stop_atr_mult) * atr,
            )
        in_position = is_long or is_short
        risk_hit = in_position and self._stop_hit(is_long=is_long, high=high, low=low)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            self._clear_trade_state()
            is_long = is_short = in_position = False
        if in_position:
            if self._entry_bar >= 0 and self._bar_idx - self._entry_bar >= int(self.config.max_hold_bars):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_trade_state()
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and atr is not None:
            self._vol_stop = close - float(self.config.initial_stop_atr_mult) * atr
            self._entry_bar = self._bar_idx
            if not self._enter(OrderSide.BUY, close):
                self._clear_trade_state()
        elif short_sig and atr is not None:
            self._vol_stop = close + float(self.config.initial_stop_atr_mult) * atr
            self._entry_bar = self._bar_idx
            if not self._enter(OrderSide.SELL, close):
                self._clear_trade_state()

    def _stop_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if not self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._vol_stop <= 0.0:
            # After a restart the entry ATR stop is unknown: close rather than hold unprotected.
            return True
        if is_long:
            return low <= self._vol_stop
        return high >= self._vol_stop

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_ema_fast
        prev_slow = self._prev_ema_slow

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._sma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._update_rsi(close)
        atr = self._update_atr(high, low, close)

        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._sma.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi_initialized
            and atr is not None
            and len(self._atr_hist) == self._atr_hist.maxlen
        ):
            self._finalize_lags()
            self._prev_close = close
            self._prev_ema_fast = float(self._ema_fast.value) if self._ema_fast.initialized else None
            self._prev_ema_slow = float(self._ema_slow.value) if self._ema_slow.initialized else None
            return None

        fast = float(self._ema_fast.value)
        slow = float(self._ema_slow.value)
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._finalize_lags()
            self._prev_close = close
            self._prev_ema_fast = fast
            self._prev_ema_slow = slow
            return None

        signal_line = float(self._macd_signal.value)
        sma20 = float(self._sma.value)
        atr_sma = sum(self._atr_hist) / len(self._atr_hist)
        trend_up = (
            fast > slow
            and self._prev_rsi_lag > 50.0
            and self._prev_macd_lag > self._prev_signal_lag
        )
        trend_down = fast < slow
        long_sig = short_sig = False
        if trade and prev_close is not None and prev_fast is not None and prev_slow is not None:
            long_sig = (
                _crossed_over(prev_close, prev_fast, close, fast)
                and trend_up
                and close > sma20
            )
            short_sig = (
                _crossed_under(prev_close, prev_slow, close, slow)
                and trend_down
                and atr > atr_sma
            )

        self._finalize_lags()
        self._prev_close = close
        self._prev_ema_fast = fast
        self._prev_ema_slow = slow
        if not trade:
            return False, False
        return long_sig, short_sig

    def _update_rsi(self, close: float) -> None:
        if self._rsi_prev_close is None:
            self._rsi_prev_close = close
            return
        change = close - self._rsi_prev_close
        self._rsi_prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        period = int(self.config.rsi_length)
        self._rsi_count += 1
        if self._rsi_count <= period:
            self._rsi_up += gain
            self._rsi_down += loss
            if self._rsi_count == period:
                self._rsi_up /= period
                self._rsi_down /= period
                self._rsi_initialized = True
                self._set_rsi()
            return
        self._rsi_up = (self._rsi_up * (period - 1) + gain) / period
        self._rsi_down = (self._rsi_down * (period - 1) + loss) / period
        self._rsi_initialized = True
        self._set_rsi()

    def _set_rsi(self) -> None:
        if self._rsi_down == 0.0:
            self._rsi_val = 100.0
        elif self._rsi_up == 0.0:
            self._rsi_val = 0.0
        else:
            rs = self._rsi_up / self._rsi_down
            self._rsi_val = 100.0 - 100.0 / (1.0 + rs)

    def _finalize_lags(self) -> None:
        if self._macd_fast.initialized and self._macd_slow.initialized and self._macd_signal.initialized:
            self._prev_macd_lag = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._prev_signal_lag = float(self._macd_signal.value)
        if self._rsi_initialized:
            self._prev_rsi_lag = self._rsi_val

    def _update_atr(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_bar_close is not None:
            tr = max(tr, abs(high - self._prev_bar_close), abs(low - self._prev_bar_close))
        self._prev_bar_close = close
        length = int(self.config.atr_length)
        if self._atr_val is None:
            self._pending_atr.append(tr)
            if len(self._pending_atr) < length:
                return None
            self._atr_val = sum(self._pending_atr) / length
        else:
            self._atr_val = ((length - 1) * self._atr_val + tr) / length
        self._atr_hist.append(self._atr_val)
        return self._atr_val

    def _clear_trade_state(self) -> None:
        self._vol_stop = 0.0
        self._entry_bar = -1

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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._sma.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._atr_hist.clear()
        self._pending_atr.clear()
        self._atr_val = None
        self._rsi_up = 0.0
        self._rsi_down = 0.0
        self._rsi_prev_close = None
        self._rsi_count = 0
        self._rsi_val = 50.0
        self._rsi_initialized = False
        self._prev_rsi_lag = 50.0
        self._prev_macd_lag = 0.0
        self._prev_signal_lag = 0.0
        self._prev_close = None
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._prev_bar_close = None
        self._bar_idx = 0
        self._clear_trade_state()
        self._exit_pending = False
