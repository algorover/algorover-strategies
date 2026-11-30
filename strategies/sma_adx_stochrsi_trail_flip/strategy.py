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
from nautilus_trader.indicators import MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-adx-stochrsi-trail-flip"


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


class _PineDmi:
    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._di_length = di_length
        self._adx = _WilderRma(adx_smoothing)
        self._tr = _WilderRma(di_length)
        self._plus = _WilderRma(di_length)
        self._minus = _WilderRma(di_length)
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
        dx = 0.0 if denom == 0.0 else abs(plus - minus) / denom * 100.0
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class SmaAdxStochrsiTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_fast_length: PositiveInt = 20
    sma_slow_length: PositiveInt = 200
    stoch_k_length: PositiveInt = 14
    stoch_d_length: PositiveInt = 3
    adx_length: PositiveInt = 10
    adx_smoothing: PositiveInt = 10
    atr_length: PositiveInt = 14
    adx_min_trend: PositiveFloat = 20.0
    stoch_buy_level: PositiveFloat = 30.0
    stoch_sell_level: PositiveFloat = 70.0
    entry_delay_bars: PositiveInt = 1
    trail_atr_mult: PositiveFloat = 2.0
    trail_step_atr_mult: PositiveFloat = 0.25
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaAdxStochrsiTrailFlip(Strategy):
    """SMA cross with ADX, StochRSI, and ATR trailing stop flip.

    FMZ index 3999 (Multi-Indicator-Trend-Following-with-Oscillator-Alert-Strategy.md).
    Long on SMA fast/slow crossover with ADX above threshold, Stoch K/D cross up,
    and K below buy level; short on mirrored crossunder. Reversal closes opposite
    side when flat-delay allows. ATR trailing stop replaces Pine pip literals.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-18: review — Stochastic %K uses bar high/low range like Pine
    ``ta.stoch(close, high, low, length)``, not close-only min/max.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    ATR trailing stop remains the loss exit; it is armed only once an entry is actually
    submitted, and a trail hit, an open position without trail state for its side (for
    example after a restart) cancels orders and latches reduce-only closes until flat
    with nothing pending.
    """

    def __init__(self, config: SmaAdxStochrsiTrailFlipConfig) -> None:
        super().__init__(config)
        if config.sma_fast_length >= config.sma_slow_length:
            raise ValueError("sma_fast_length must be less than sma_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast_length))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow_length))
        self._dmi = _PineDmi(int(config.adx_length), int(config.adx_smoothing))
        self._atr = _WilderAtr(int(config.atr_length))
        k_len = int(config.stoch_k_length)
        d_len = int(config.stoch_d_length)
        self._stoch_highs: deque[float] = deque(maxlen=k_len)
        self._stoch_lows: deque[float] = deque(maxlen=k_len)
        self._stoch_k_hist: deque[float] = deque(maxlen=d_len)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_stoch_k: float | None = None
        self._prev_stoch_d: float | None = None
        self._bars_flat = 999
        self._trail_stop = 0.0
        self._trail_peak = 0.0
        self._trail_is_long: bool | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._clear_trail()
        trail_hit = in_position and self._stop_hit(bar, is_long=is_long)
        signals = self._advance(bar, trade=True)
        if trail_hit:
            self._bars_flat = 0
        if self._exit_pending or trail_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            if not in_position:
                self._bars_flat += 1
            return
        long_sig, short_sig = signals
        if in_position:
            can_reenter = self._bars_flat > int(self.config.entry_delay_bars)
            if can_reenter and ((is_long and short_sig) or (is_short and long_sig)):
                # Close reduce-only first; the new side opens only once actually flat.
                self._deferred_entry = (OrderSide.SELL if is_long else OrderSide.BUY, close)
                self._bars_flat = 0
                self.close_all_positions(trade_id, reduce_only=True)
                return
            self._update_trail(is_long=is_long, high=high, low=low)
            return
        if long_sig:
            self._enter(OrderSide.BUY, close)
            self._bars_flat = 0
        elif short_sig:
            self._enter(OrderSide.SELL, close)
            self._bars_flat = 0
        else:
            self._bars_flat += 1

    def _stoch_pair(self, close: float) -> tuple[float, float] | None:
        k_len = int(self.config.stoch_k_length)
        if len(self._stoch_highs) < k_len:
            return None
        lo, hi = min(self._stoch_lows), max(self._stoch_highs)
        stoch_k = 50.0 if hi <= lo else 100.0 * (close - lo) / (hi - lo)
        self._stoch_k_hist.append(stoch_k)
        if len(self._stoch_k_hist) < int(self.config.stoch_d_length):
            return None
        stoch_d = sum(self._stoch_k_hist) / len(self._stoch_k_hist)
        return stoch_k, stoch_d

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        prev_k = self._prev_stoch_k
        prev_d = self._prev_stoch_d
        self._stoch_highs.append(high)
        self._stoch_lows.append(low)
        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        self._dmi.update(high, low, close)
        self._atr.update(high, low, close)
        pair = self._stoch_pair(close)
        if not (
            self._sma_fast.initialized
            and self._sma_slow.initialized
            and self._dmi.initialized
            and self._atr.value is not None
            and pair is not None
            and prev_fast is not None
            and prev_slow is not None
            and prev_k is not None
            and prev_d is not None
        ):
            if pair is not None:
                self._prev_stoch_k, self._prev_stoch_d = pair
            if self._sma_fast.initialized and self._sma_slow.initialized:
                self._prev_fast = float(self._sma_fast.value)
                self._prev_slow = float(self._sma_slow.value)
            return None
        stoch_k, stoch_d = pair
        fast = float(self._sma_fast.value)
        slow = float(self._sma_slow.value)
        adx_ok = self._dmi.adx > float(self.config.adx_min_trend)
        buy_level = float(self.config.stoch_buy_level)
        sell_level = float(self.config.stoch_sell_level)
        sma_cross = crossed_over(prev_fast, prev_slow, fast, slow)
        sma_crossunder = crossed_under(prev_fast, prev_slow, fast, slow)
        stoch_cross = crossed_over(prev_k, prev_d, stoch_k, stoch_d)
        stoch_crossunder = crossed_under(prev_k, prev_d, stoch_k, stoch_d)
        long_sig = sma_cross and adx_ok and stoch_cross and stoch_k < buy_level
        short_sig = sma_crossunder and adx_ok and stoch_crossunder and stoch_k > sell_level
        self._prev_fast = fast
        self._prev_slow = slow
        self._prev_stoch_k = stoch_k
        self._prev_stoch_d = stoch_d
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _init_trail(self, *, short: bool, price: float, atr: float) -> None:
        dist = atr * float(self.config.trail_atr_mult)
        self._trail_is_long = not short
        if short:
            self._trail_peak = price
            self._trail_stop = price + dist
        else:
            self._trail_peak = price
            self._trail_stop = price - dist

    def _update_trail(self, *, is_long: bool, high: float, low: float) -> None:
        atr = self._atr.value
        if atr is None or self._trail_stop <= 0.0:
            return
        dist = atr * float(self.config.trail_atr_mult)
        step = atr * float(self.config.trail_step_atr_mult)
        if is_long:
            if high > self._trail_peak + step:
                self._trail_peak = high
                candidate = self._trail_peak - dist
                if candidate > self._trail_stop:
                    self._trail_stop = candidate
        else:
            if low < self._trail_peak - step:
                self._trail_peak = low
                candidate = self._trail_peak + dist
                if candidate < self._trail_stop:
                    self._trail_stop = candidate

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source ATR trailing stop; a position without trail state for its side is closed."""
        if self._trail_stop <= 0.0 or self._trail_is_long is not is_long:
            # Restart or unknown position: the entry-bar ATR trail is not recoverable.
            return True
        if is_long:
            return bar.low.as_double() <= self._trail_stop
        return bar.high.as_double() >= self._trail_stop

    def _clear_trail(self) -> None:
        self._trail_stop = 0.0
        self._trail_peak = 0.0
        self._trail_is_long = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_trail()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        # Arm the source ATR trail only once an entry was actually submitted.
        self._init_trail(short=side == OrderSide.SELL, price=price, atr=float(self._atr.value or 0.0))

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

    def on_reset(self) -> None:
        self._prev_fast = None
        self._prev_slow = None
        self._prev_stoch_k = None
        self._prev_stoch_d = None
        self._bars_flat = 999
        self._clear_trail()
        self._stoch_highs.clear()
        self._stoch_lows.clear()
        self._stoch_k_hist.clear()
        self._exit_pending = False
        self._deferred_entry = None
