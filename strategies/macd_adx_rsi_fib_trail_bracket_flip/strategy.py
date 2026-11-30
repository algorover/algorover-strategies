from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-adx-rsi-fib-trail-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value


class _PineDmiAdx:
    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._plus = _WilderRma(di_length)
        self._minus = _WilderRma(di_length)
        self._tr = _WilderRma(di_length)
        self._adx = _WilderRma(adx_smoothing)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        tr_r = self._tr.update(tr)
        if plus_r is None or minus_r is None or tr_r is None or tr_r == 0.0:
            return None
        plus_di = 100.0 * plus_r / tr_r
        minus_di = 100.0 * minus_r / tr_r
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return None
        self.adx = adx_r
        return self.adx


class MacdAdxRsiFibTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_di_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    adx_ema_length: PositiveInt = 30
    adx_constant: PositiveFloat = 19.0
    fib_lookback: PositiveInt = 50
    sma_lookback: PositiveInt = 30
    macd_fast_length: PositiveInt = 15
    macd_slow_length: PositiveInt = 30
    macd_signal_length: PositiveInt = 9
    macd_lookback: PositiveInt = 100
    macd_band_scale: PositiveFloat = 0.729
    rsi_length: PositiveInt = 50
    rsi_sma_length: PositiveInt = 50
    trailing_stop_long_pct: PositiveFloat = 2.0
    trailing_stop_short_pct: PositiveFloat = 2.0
    long_trail_profit_start_pct: PositiveFloat = 2.0
    short_trail_profit_start_pct: PositiveFloat = 2.0
    max_long_stop_loss_pct: PositiveFloat = 3.0
    max_short_stop_loss_pct: PositiveFloat = 2.5
    long_take_profit_pct: PositiveFloat = 100.0
    short_take_profit_pct: PositiveFloat = 100.0
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdAdxRsiFibTrailBracketFlip(Strategy):
    """MACD cross with ADX, RSI, SMA and fib midline plus staged trailing brackets.

    FMZ index 4644 (指数移动平均线穿越及上轨突破瞬时意图策略Moving-Average-Crossover-and-
    Upper-Rail-Breakthrough-Impulse-Strategy.md). Long on MACD bullish cross below the scaled
    MACD band with ADX above threshold, close under SMA and RSI under its SMA while below the
    50% fib midline; short mirrors. Fixed stop until profit start, then ratcheting trail; 100% TP.
    Source decision TF ``60`` → ``1-HOUR-LAST-EXTERNAL`` (backtest header ``1m`` ignored).

    Managed runtime contract (Strategy Refactor V3): openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction`` 0.3
    replaces Pine 95% equity sizing). A bracket exit latches (cancel open orders, keep
    closing reduce-only) until flat with nothing pending; no entry on that path. After a
    restart an open position without bracket state re-anchors the fixed stop to the
    actual average entry price; a net position without a strategy position record is
    closed through the latch.
    """

    def __init__(self, config: MacdAdxRsiFibTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.trailing_stop_long_pct < 100.0:
            raise ValueError("trailing_stop_long_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.trailing_stop_short_pct < 100.0:
            raise ValueError("trailing_stop_short_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.max_long_stop_loss_pct < 100.0:
            raise ValueError("max_long_stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.max_short_stop_loss_pct < 100.0:
            raise ValueError("max_short_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dmi = _PineDmiAdx(int(config.adx_di_length), int(config.adx_smoothing))
        self._adx_ema = ExponentialMovingAverage(int(config.adx_ema_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._sma = SimpleMovingAverage(int(config.sma_lookback))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_sma = SimpleMovingAverage(int(config.rsi_sma_length))
        lookback = int(config.macd_lookback)
        fib = int(config.fib_lookback)
        self._macd_history: deque[float] = deque(maxlen=lookback)
        self._high_history: deque[float] = deque(maxlen=fib)
        self._low_history: deque[float] = deque(maxlen=fib)
        self._rsi_history: deque[float] = deque(maxlen=int(config.rsi_sma_length) + 2)
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._start_trail = 0
        self._trailing_long = 0.0
        self._trailing_short = 0.0
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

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
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and not self._open_positions()):
            if self._latch_exit(in_position):
                self._reset_trail()
                # Keep indicators current while the exit latch is active; no entry on this path.
                self._advance(bar, trade=False)
                return
            is_long = is_short = False

        if is_long or is_short:
            if self._entry_price <= 0.0:
                self._rebuild_entry_anchor()
            self._update_trail_state(close=close, long=is_long)
            if self._bracket_hit(high=high, low=low, long=is_long):
                self._latch_exit(True)
                self._reset_trail()
                self._advance(bar, trade=False)
                return

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long and not is_short:
            self._entry_price = close
            self._start_trail = 0
            self._trailing_long = close * (1.0 - float(self.config.max_long_stop_loss_pct) * 0.01)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short and not is_long:
            self._entry_price = close
            self._start_trail = 0
            self._trailing_short = close * (1.0 + float(self.config.max_short_stop_loss_pct) * 0.01)
            self._enter(OrderSide.SELL, close)

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _rebuild_entry_anchor(self) -> None:
        """Restart recovery: anchor the fixed stop stage to the actual average entry price."""
        positions = self._open_positions()
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry > 0.0:
            self._entry_price = entry
            self._start_trail = 0

    def _reset_trail(self) -> None:
        self._start_trail = 0
        self._trailing_long = 0.0
        self._trailing_short = 0.0
        self._entry_price = 0.0

    def _update_trail_state(self, *, close: float, long: bool) -> None:
        if self._entry_price <= 0.0:
            return
        if long:
            profit_start = float(self.config.long_trail_profit_start_pct) * 0.01
            if close >= self._entry_price * (1.0 + profit_start):
                self._start_trail = 1
            if self._start_trail == 1:
                stop_measure = close * (1.0 - float(self.config.trailing_stop_long_pct) * 0.01)
                self._trailing_long = max(stop_measure, self._trailing_long)
            else:
                self._trailing_long = self._entry_price * (
                    1.0 - float(self.config.max_long_stop_loss_pct) * 0.01
                )
        else:
            profit_start = float(self.config.short_trail_profit_start_pct) * 0.01
            if close <= self._entry_price * (1.0 - profit_start):
                self._start_trail = -1
            if self._start_trail == -1:
                stop_measure = close * (1.0 + float(self.config.trailing_stop_short_pct) * 0.01)
                self._trailing_short = (
                    min(stop_measure, self._trailing_short)
                    if self._trailing_short > 0.0
                    else stop_measure
                )
            else:
                self._trailing_short = self._entry_price * (
                    1.0 + float(self.config.max_short_stop_loss_pct) * 0.01
                )

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if long and self._trailing_long > 0.0:
            tp = self._entry_price * (1.0 + float(self.config.long_take_profit_pct) * 0.01)
            return low <= self._trailing_long or high >= tp
        if not long and self._trailing_short > 0.0:
            tp = self._entry_price * (1.0 - float(self.config.short_take_profit_pct) * 0.01)
            return high >= self._trailing_short or low <= tp
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._high_history.append(high)
        self._low_history.append(low)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._sma.update_raw(close)
        self._rsi.update_raw(close)
        self._dmi.update(high, low, close)
        if not (
            self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._sma.initialized
            and self._rsi.initialized
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        self._macd_history.append(macd_line)
        rsi_pct = float(self._rsi.value) * 100.0
        self._rsi_history.append(rsi_pct)
        self._rsi_sma.update_raw(rsi_pct)
        if self._dmi.adx is not None:
            self._adx_ema.update_raw(float(self._dmi.adx))
        if not (
            self._rsi_sma.initialized
            and self._adx_ema.initialized
            and len(self._macd_history) >= int(self.config.macd_lookback)
            and len(self._high_history) >= int(self.config.fib_lookback)
            and len(self._low_history) >= int(self.config.fib_lookback)
        ):
            self._prev_macd, self._prev_signal = macd_line, signal_line
            return None

        scale = float(self.config.macd_band_scale)
        sapust = max(self._macd_history) * scale
        sapalt = min(self._macd_history) * scale
        hi = max(self._high_history)
        lo = min(self._low_history)
        fib_mid = lo + (hi - lo) * 0.50
        sma_val = float(self._sma.value)
        rsi_sma_val = float(self._rsi_sma.value)
        adx_sig = float(self._dmi.adx)

        long_sig = (
            _crossed_over(self._prev_macd, self._prev_signal, macd_line, signal_line)
            and macd_line < sapalt
            and adx_sig > float(self.config.adx_constant)
            and close < sma_val
            and rsi_pct < rsi_sma_val
            and close < fib_mid
        )
        short_sig = (
            _crossed_under(self._prev_macd, self._prev_signal, macd_line, signal_line)
            and macd_line > sapust
            and adx_sig > float(self.config.adx_constant)
            and close > sma_val
            and rsi_pct > rsi_sma_val
            and close > fib_mid
        )
        self._prev_macd, self._prev_signal = macd_line, signal_line
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
