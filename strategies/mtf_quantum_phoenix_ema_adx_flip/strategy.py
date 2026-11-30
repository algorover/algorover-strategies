from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _AdxOnly:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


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


class _PineSuperTrend:
    """Pine v5 ``ta.supertrend`` direction (1 uptrend, -1 downtrend)."""

    def __init__(self, factor: float, atr_period: int) -> None:
        self._factor = factor
        self._atr = _WilderAtr(atr_period)
        self.direction = 1
        self._up = 0.0
        self._down = 0.0
        self._prev_close: float | None = None
        self._ready = False

    def update(self, high: float, low: float, close: float) -> bool:
        atr_val = self._atr.update(high, low, close)
        if atr_val is None:
            return False
        hl2 = (high + low) / 2.0
        basic_up = hl2 - self._factor * atr_val
        basic_down = hl2 + self._factor * atr_val
        if not self._ready:
            self._up = basic_up
            self._down = basic_down
            self._prev_close = close
            self._ready = True
            return True
        prev_close = self._prev_close if self._prev_close is not None else close
        prev_up, prev_down = self._up, self._down
        up = max(basic_up, prev_up) if prev_close > prev_up else basic_up
        down = min(basic_down, prev_down) if prev_close < prev_down else basic_down
        if self.direction == -1 and close > prev_down:
            self.direction = 1
        elif self.direction == 1 and close < prev_up:
            self.direction = -1
        self._up = up
        self._down = down
        self._prev_close = close
        return True

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self._atr = _WilderAtr(self._atr._length)
        self.direction = 1
        self._up = 0.0
        self._down = 0.0
        self._prev_close = None
        self._ready = False


STRATEGY_SLUG = "mtf-quantum-phoenix-ema-adx-flip"


class MtfQuantumPhoenixEmaAdxFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_fast_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    supertrend_factor: PositiveFloat = 3.0
    supertrend_period: PositiveInt = 7
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    volume_length: PositiveInt = 20
    volume_filter: bool = True
    take_profit_pct: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 1.5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfQuantumPhoenixEmaAdxFlip(Strategy):
    """Daily EMA stack with HTF trend, RSI/MACD, SuperTrend, ADX, and bracket exits.

    FMZ index 4086 (Multi-Timeframe-Trend-Confirmed-Quantitative-Breakout-Trading-Strategy.md).
    Executable Pine ``period: 1d``; ``request.security(..., "60", ...)`` EMA50/200 MTF filter;
    ``ta.supertrend(3,7)``, ``ta.dmi(14,14)`` ADX, optional volume > SMA20; percent TP/SL
    bracket plus MACD/RSI conditional close. Source ``period: 1d`` → ``1-DAY``.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction``
    0.3 at leverage 1 replaces the source ``notional_fraction`` 0.3). An opposite
    signal (or a same-bar indicator close followed by a new entry) closes reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The percent brackets are stored only once the entry is
    submitted; a bracket hit cancels open orders and latches reduce-only closing until
    flat with nothing pending. After a restart, missing bracket state is rebuilt from the
    position ``avg_px_open``; a net position without a strategy position record is
    closed through the latch. The RSI gates compare the Nautilus 0-1 RSI value with the
    source 0-100 thresholds; that signal logic is kept unchanged (owner decision).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch and restart bracket rebuild.
    """

    def __init__(self, config: MtfQuantumPhoenixEmaAdxFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0 < config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be above 0 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema50 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._htf_ema50 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._htf_ema200 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast: float | None = None
        self._macd_slow: float | None = None
        self._macd_signal: float | None = None
        self._macd_hist = 0.0
        self._supertrend = _PineSuperTrend(float(config.supertrend_factor), int(config.supertrend_period))
        self._adx = _AdxOnly(int(config.adx_length), int(config.adx_length))
        self._vol_sma = SimpleMovingAverage(int(config.volume_length))
        self._entry_price = 0.0
        self._take_profit = 0.0
        self._stop_price = 0.0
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
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_sig, short_sig, long_close, short_close = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        # Source MACD/RSI conditional closes run before entries on the same bar.
        closing = (is_long and long_close) or (is_short and short_close)
        if closing:
            is_long = is_short = False

        side = None
        if not self._has_pending():
            if long_sig and not is_long:
                side = OrderSide.BUY
            elif short_sig and not is_short:
                side = OrderSide.SELL
        if side is None:
            if closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        stop, take_profit = self._brackets_from(close, long=side == OrderSide.BUY)
        if in_position:
            # Close the current position first; open only once actually flat.
            self._deferred_entry = (side, close, stop, take_profit)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, stop, take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop, take_profit)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf_ema50.update_raw(close)
        self._htf_ema200.update_raw(close)

    def _update_macd(self, close: float) -> None:
        fast = int(self.config.macd_fast)
        slow = int(self.config.macd_slow)
        signal = int(self.config.macd_signal)
        alpha_f = 2.0 / (fast + 1.0)
        alpha_s = 2.0 / (slow + 1.0)
        alpha_sig = 2.0 / (signal + 1.0)
        self._macd_fast = close if self._macd_fast is None else alpha_f * close + (1.0 - alpha_f) * self._macd_fast
        self._macd_slow = close if self._macd_slow is None else alpha_s * close + (1.0 - alpha_s) * self._macd_slow
        if self._macd_fast is None or self._macd_slow is None:
            return
        macd_line = self._macd_fast - self._macd_slow
        self._macd_signal = macd_line if self._macd_signal is None else alpha_sig * macd_line + (1.0 - alpha_sig) * self._macd_signal
        self._macd_hist = macd_line - self._macd_signal

    def _mtf_up(self) -> bool:
        return (
            self._htf_ema50.initialized
            and self._htf_ema200.initialized
            and float(self._htf_ema50.value) > float(self._htf_ema200.value)
        )

    def _mtf_down(self) -> bool:
        return (
            self._htf_ema50.initialized
            and self._htf_ema200.initialized
            and float(self._htf_ema50.value) < float(self._htf_ema200.value)
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._ema50.update_raw(close)
        self._ema200.update_raw(close)
        self._rsi.update_raw(close)
        self._update_macd(close)
        self._supertrend.update(high, low, close)
        self._adx.update(high, low, close)
        self._vol_sma.update_raw(volume)

        long_sig = short_sig = long_close = short_close = False
        if (
            trade
            and self._ema50.initialized
            and self._ema200.initialized
            and self._rsi.initialized
            and self._supertrend.initialized
            and self._adx.initialized
            and self._macd_signal is not None
        ):
            ema50 = float(self._ema50.value)
            ema200 = float(self._ema200.value)
            rsi_val = float(self._rsi.value)
            vol_ok = not self.config.volume_filter or (
                self._vol_sma.initialized and volume > float(self._vol_sma.value)
            )
            bullish = self._supertrend.direction == 1 and self._adx.adx > float(self.config.adx_threshold) and vol_ok
            bearish = self._supertrend.direction == -1 and self._adx.adx > float(self.config.adx_threshold) and vol_ok
            long_sig = (
                close > ema200
                and ema50 > ema200
                and 40.0 < rsi_val < 70.0
                and self._macd_hist > 0.0
                and self._mtf_up()
                and bullish
            )
            short_sig = (
                close < ema200
                and ema50 < ema200
                and 30.0 < rsi_val < 60.0
                and self._macd_hist < 0.0
                and self._mtf_down()
                and bearish
            )
            long_close = self._macd_hist < 0.0 or rsi_val > 70.0
            short_close = self._macd_hist > 0.0 or rsi_val < 30.0

        return long_sig, short_sig, long_close, short_close

    def _brackets_from(self, entry: float, *, long: bool) -> tuple[float, float]:
        """Return (stop, take_profit) percent offsets from ``entry``."""
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if long:
            return entry * (1.0 - sl), entry * (1.0 + tp)
        return entry * (1.0 + sl), entry * (1.0 - tp)

    def _restore_brackets(self, *, long: bool) -> bool:
        """Rebuild missing bracket state from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        self._stop_price, self._take_profit = self._brackets_from(entry, long=long)
        return True

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._entry_price <= 0.0 and not self._restore_brackets(long=long):
            # Net position without a strategy position record: exit, never hold unprotected.
            return True
        if long:
            return high >= self._take_profit or low <= self._stop_price
        return low <= self._take_profit or high >= self._stop_price

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._take_profit = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._entry_price = price
        self._stop_price = stop
        self._take_profit = take_profit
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
        self._ema50.reset()
        self._ema200.reset()
        self._htf_ema50.reset()
        self._htf_ema200.reset()
        self._rsi.reset()
        self._macd_fast = None
        self._macd_slow = None
        self._macd_signal = None
        self._macd_hist = 0.0
        self._supertrend.reset()
        self._adx.reset()
        self._vol_sma.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
