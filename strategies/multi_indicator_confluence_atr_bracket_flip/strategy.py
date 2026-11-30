from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-confluence-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class _DmiAdx:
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
        plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus_di + minus_di
        dx = abs(plus_di - minus_di) / (1.0 if denom == 0.0 else denom)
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


class MultiIndicatorConfluenceAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma200_length: PositiveInt = 200
    ema20_length: PositiveInt = 20
    ema50_length: PositiveInt = 50
    adx_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stoch_length: PositiveInt = 14
    stoch_smooth: PositiveInt = 3
    cci_length: PositiveInt = 20
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    obv_ema_length: PositiveInt = 20
    volume_ma_length: PositiveInt = 20
    volume_spike_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 2.0
    take_atr_mult: PositiveFloat = 4.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiIndicatorConfluenceAtrBracketFlip(Strategy):
    """Strict multi-indicator confluence entries with ATR brackets.

    FMZ index 3962 (Multi-Indicator-Comprehensive-Analysis-Quantitative-Trading-Strategy-Trend-Momentum-and-Volatility-Collaborative-Prediction-Model.md).
    Long requires rising ADX, MACD/RSI/stoch/CCI/BB/OBV/volume/EMA-cross filters above
    SMA200; short mirrors below SMA200. ATR stop 2x and take 4x fixed at entry close.
    Plot-only indicators omitted. Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.
    2026-08-18: fix ATR brackets to stay at entry levels (Pine strategy.exit), not refresh.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The ATR bracket stop is the
    loss exit: a completed-bar breach cancels open orders and closes reduce-only,
    latching until flat with nothing pending. A reversal closes reduce-only first and
    opens only in ``on_position_closed`` once flat with no pending orders. A position
    without bracket state (restart) or without a strategy position record is closed
    through the latch, because the entry ATR distance cannot be rebuilt.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal
    and exit latch.
    """

    def __init__(self, config: MultiIndicatorConfluenceAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._sma200: deque[float] = deque(maxlen=int(config.sma200_length))
        self._ema20 = ExponentialMovingAverage(int(config.ema20_length))
        self._ema50 = ExponentialMovingAverage(int(config.ema50_length))
        self._dmi = _DmiAdx(int(config.adx_length), int(config.adx_length))
        self._adx_hist: deque[float] = deque(maxlen=3)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._stoch_highs: deque[float] = deque(maxlen=int(config.stoch_length))
        self._stoch_lows: deque[float] = deque(maxlen=int(config.stoch_length))
        self._stoch_k_hist: deque[float] = deque(maxlen=int(config.stoch_smooth))
        self._stoch_d_hist: deque[float] = deque(maxlen=int(config.stoch_smooth))
        self._cci_closes: deque[float] = deque(maxlen=int(config.cci_length))
        self._bb_closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._obv = 0.0
        self._prev_close: float | None = None
        self._obv_ema = ExponentialMovingAverage(int(config.obv_ema_length))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_ema20 = 0.0
        self._prev_ema50 = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Restart without bracket state (the ATR distance at entry is unknown): exit.
        stop_missing = in_position and (
            self._stop_price <= 0.0 or self._strategy_entry() is None
        )
        stop_hit = in_position and self._stop_price > 0.0 and (
            low <= self._stop_price if is_long else high >= self._stop_price
        )
        take_hit = in_position and self._take_profit_price > 0.0 and (
            high >= self._take_profit_price if is_long else low <= self._take_profit_price
        )
        signals = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit or stop_missing:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif take_hit:
            # The source submits no entry on a bracket-exit bar (the close is pending).
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        sl_mult = float(self.config.stop_atr_mult)
        tp_mult = float(self.config.take_atr_mult)
        if long:
            self._stop_price = entry - sl_mult * atr_val
            self._take_profit_price = entry + tp_mult * atr_val
        else:
            self._stop_price = entry + sl_mult * atr_val
            self._take_profit_price = entry - tp_mult * atr_val

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _rising(self, values: deque[float]) -> bool:
        if len(values) < 3:
            return False
        seq = list(values)
        return seq[-1] > seq[-2] > seq[-3]

    def _falling(self, values: deque[float]) -> bool:
        if len(values) < 3:
            return False
        seq = list(values)
        return seq[-1] < seq[-2] < seq[-3]

    def _stoch_kd(self, close: float, high: float, low: float) -> tuple[float, float] | None:
        self._stoch_highs.append(high)
        self._stoch_lows.append(low)
        if len(self._stoch_highs) < self._stoch_highs.maxlen:
            return None
        highest = max(self._stoch_highs)
        lowest = min(self._stoch_lows)
        raw_k = 50.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._stoch_k_hist.append(raw_k)
        if len(self._stoch_k_hist) < self._stoch_k_hist.maxlen:
            return None
        k = sum(self._stoch_k_hist) / len(self._stoch_k_hist)
        self._stoch_d_hist.append(k)
        if len(self._stoch_d_hist) < self._stoch_d_hist.maxlen:
            return None
        d = sum(self._stoch_d_hist) / len(self._stoch_d_hist)
        return k, d

    def _cci(self, close: float) -> float | None:
        self._cci_closes.append(close)
        if len(self._cci_closes) < self._cci_closes.maxlen:
            return None
        values = list(self._cci_closes)
        mean = sum(values) / len(values)
        dev = sum(abs(v - mean) for v in values) / len(values)
        if dev == 0.0:
            return 0.0
        return (close - mean) / (0.015 * dev)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._sma200.append(close)
        self._ema20.update_raw(close)
        self._ema50.update_raw(close)
        self._dmi.update(high, low, close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._bb_closes.append(close)
        self._volumes.append(volume)
        self._atr.update(high, low, close)
        if self._prev_close is not None:
            if close > self._prev_close:
                self._obv += volume
            elif close < self._prev_close:
                self._obv -= volume
        self._obv_ema.update_raw(self._obv)
        self._prev_close = close

        if not (
            len(self._sma200) == self._sma200.maxlen
            and self._ema20.initialized
            and self._ema50.initialized
            and self._dmi.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._obv_ema.initialized
            and len(self._volumes) == self._volumes.maxlen
            and len(self._bb_closes) == self._bb_closes.maxlen
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        stoch = self._stoch_kd(close, high, low)
        cci_val = self._cci(close)
        if stoch is None or cci_val is None:
            return None

        values = list(self._bb_closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        bb_upper = basis + float(self.config.bb_mult) * deviation
        bb_lower = basis - float(self.config.bb_mult) * deviation
        sma200 = sum(self._sma200) / len(self._sma200)
        vol_ma = sum(self._volumes) / len(self._volumes)
        volume_spike = volume > float(self.config.volume_spike_mult) * vol_ma

        self._adx_hist.append(self._dmi.adx)
        trend_up = self._rising(self._adx_hist)
        trend_down = self._falling(self._adx_hist)
        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)
        golden_cross = _crossed_over(self._prev_ema20, self._prev_ema50, ema20, ema50)
        death_cross = _crossed_under(self._prev_ema20, self._prev_ema50, ema20, ema50)
        self._prev_ema20, self._prev_ema50 = ema20, ema50

        rsi_val = float(self._rsi.value) * 100.0
        signal_line = float(self._macd_signal.value)
        stoch_k, stoch_d = stoch
        obv_ema = float(self._obv_ema.value)

        long_sig = (
            trend_up
            and rsi_val < 70.0
            and macd_line > signal_line
            and stoch_k > 20.0
            and cci_val > -100.0
            and close > bb_upper
            and self._obv > obv_ema
            and volume_spike
            and golden_cross
            and close > sma200
        )
        short_sig = (
            trend_down
            and rsi_val > 30.0
            and macd_line < signal_line
            and stoch_d < 80.0
            and cci_val < 100.0
            and close < bb_lower
            and self._obv < obv_ema
            and volume_spike
            and death_cross
            and close < sma200
        )
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open(self, side: OrderSide, close: float) -> None:
        """Anchor the ATR bracket at the signal close, then submit one sized opening."""
        atr_val = self._atr.value
        if atr_val is not None:
            self._set_brackets(close, atr_val, long=side == OrderSide.BUY)
        if not self._enter(side, close):
            self._clear_brackets()

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma200.clear()
        self._adx_hist.clear()
        self._stoch_highs.clear()
        self._stoch_lows.clear()
        self._stoch_k_hist.clear()
        self._stoch_d_hist.clear()
        self._cci_closes.clear()
        self._bb_closes.clear()
        self._volumes.clear()
        self._obv = 0.0
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
