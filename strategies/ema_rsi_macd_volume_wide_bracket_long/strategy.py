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


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = fast
        self._slow = slow
        self._signal_period = signal
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self.macd = 0.0
        self.signal = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._signal_warmup = 0
        self.initialized = False

    def update(self, close: float) -> None:
        self._prev_macd = self.macd
        self._prev_signal = self.signal
        self._fast_ema = _ema_next(self._fast_ema, close, self._fast)
        self._slow_ema = _ema_next(self._slow_ema, close, self._slow)
        if self._fast_ema is None or self._slow_ema is None:
            return
        self.macd = self._fast_ema - self._slow_ema
        self._signal_ema = _ema_next(self._signal_ema, self.macd, self._signal_period)
        if self._signal_ema is not None:
            self.signal = self._signal_ema
            self._signal_warmup += 1
        if self._signal_warmup >= self._signal_period:
            self.initialized = True

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_macd, self._prev_signal, self.macd, self.signal)

    def bearish_cross(self) -> bool:
        return _crossed_under(self._prev_macd, self._prev_signal, self.macd, self.signal)


STRATEGY_SLUG = "ema-rsi-macd-volume-wide-bracket-long"


class EmaRsiMacdVolumeWideBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_10_length: PositiveInt = 10
    ema_20_length: PositiveInt = 20
    ema_50_length: PositiveInt = 50
    ema_100_length: PositiveInt = 100
    ema_200_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_long_threshold: PositiveFloat = 55.0
    rsi_exit_threshold: PositiveFloat = 45.0
    volume_ma_length: PositiveInt = 20
    volume_spike_mult: PositiveFloat = 1.5
    trend_lookback: PositiveInt = 50
    stop_loss_close_mult: PositiveFloat = 0.98
    take_profit_close_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiMacdVolumeWideBracketLong(Strategy):
    """Multi-EMA stack long with volume spike and wide close-based brackets.

    FMZ index 3993. Long on EMA10/20 cross up with price above EMA50/100/200,
    RSI above 55, bullish trend midpoint and simultaneous MACD cross with volume
    spike. Close long on mirrored crossunder stack. Brackets at close times 0.98
    stop and 2.0 limit refreshed each bar per Pine. Source 1h bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The Pine close-relative brackets are re-anchored every bar and
    are not a loss exit, so an added ``stop_loss_pct`` (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until actually flat with nothing pending.

    Review 2026-08-18: MACD switched from SMA to EMA to match Pine ``ta.macd``.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: EmaRsiMacdVolumeWideBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema10: float | None = None
        self._ema20: float | None = None
        self._ema50: float | None = None
        self._ema100: float | None = None
        self._ema200: float | None = None
        self._prev_ema10: float | None = None
        self._prev_ema20: float | None = None
        self._highs: deque[float] = deque(maxlen=int(config.trend_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.trend_lookback))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _MacdEmaSignal(12, 26, 9)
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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        elif is_long:
            stop = close * float(self.config.stop_loss_close_mult)
            limit = close * float(self.config.take_profit_close_mult)
            if low <= stop or high >= limit:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
        if signals is None:
            return
        long_sig, short_sig = signals
        if short_sig and is_long and not self._has_pending():
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if long_sig and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not is_long or not positions:
            # Short or unrecorded net position (restart/external): exit rather than hold.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        return low * 100.0 <= entry * (100.0 - pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        prev_fast = self._prev_ema10
        prev_slow = self._prev_ema20
        self._ema10 = _ema_next(self._ema10, close, int(self.config.ema_10_length))
        self._ema20 = _ema_next(self._ema20, close, int(self.config.ema_20_length))
        self._ema50 = _ema_next(self._ema50, close, int(self.config.ema_50_length))
        self._ema100 = _ema_next(self._ema100, close, int(self.config.ema_100_length))
        self._ema200 = _ema_next(self._ema200, close, int(self.config.ema_200_length))
        self._rsi.update(close)
        self._macd.update(close)
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        if prev_fast is None or prev_slow is None:
            self._prev_ema10 = self._ema10
            self._prev_ema20 = self._ema20
            return None
        if not (
            self._ema10 is not None
            and self._ema20 is not None
            and self._ema50 is not None
            and self._ema100 is not None
            and self._ema200 is not None
            and self._rsi.initialized
            and self._macd.initialized
            and len(self._highs) == self._highs.maxlen
            and len(self._volumes) == self._volumes.maxlen
        ):
            self._prev_ema10 = self._ema10
            self._prev_ema20 = self._ema20
            return None
        higher_high = max(self._highs)
        lower_low = min(self._lows)
        trend_mid = (higher_high + lower_low) / 2.0
        trend_bull = close > trend_mid
        trend_bear = close < trend_mid
        vol_ma = sum(self._volumes) / len(self._volumes)
        strong_volume = volume > vol_ma * float(self.config.volume_spike_mult)
        rsi_val = self._rsi.value
        long_sig = (
            _crossed_over(prev_fast, prev_slow, self._ema10, self._ema20)
            and close > self._ema50
            and close > self._ema100
            and close > self._ema200
            and rsi_val > float(self.config.rsi_long_threshold)
            and trend_bull
            and self._macd.bullish_cross()
            and strong_volume
        )
        short_sig = (
            _crossed_under(prev_fast, prev_slow, self._ema10, self._ema20)
            and close < self._ema50
            and close < self._ema100
            and close < self._ema200
            and rsi_val < float(self.config.rsi_exit_threshold)
            and trend_bear
            and self._macd.bearish_cross()
            and strong_volume
        )
        self._prev_ema10 = self._ema10
        self._prev_ema20 = self._ema20
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._ema10 = self._ema20 = self._ema50 = self._ema100 = self._ema200 = None
        self._prev_ema10 = self._prev_ema20 = None
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._exit_pending = False
