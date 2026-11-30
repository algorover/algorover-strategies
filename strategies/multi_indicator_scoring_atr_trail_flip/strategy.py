from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-scoring-atr-trail-flip"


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


def _wma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    seq = list(values)[-length:]
    weights = range(1, length + 1)
    return sum(v * w for v, w in zip(seq, weights)) / sum(weights)


def _hma(closes: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_len = max(1, round(sqrt(length)))
    if len(closes) < length:
        return None
    raw: list[float] = []
    for end in range(length, len(closes) + 1):
        window = deque(list(closes)[end - length : end], maxlen=length)
        wma_half = _wma(window, half)
        wma_full = _wma(window, length)
        if wma_half is None or wma_full is None:
            return None
        raw.append(2.0 * wma_half - wma_full)
    if len(raw) < sqrt_len:
        return None
    return sum(raw[-sqrt_len:]) / sqrt_len


class MultiIndicatorScoringAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_length: PositiveInt = 14
    min_signal_strength: PositiveFloat = 1.1
    use_ichimoku: bool = True
    use_hma: bool = True
    use_rsi: bool = True
    use_stoch: bool = True
    use_cci: bool = True
    use_macd: bool = True
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 3.0
    trail_atr_mult: PositiveFloat = 5.0
    trail_offset_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiIndicatorScoringAtrTrailFlip(Strategy):
    """Multi-indicator scoring sum with ATR stop and trail.

    FMZ index 3981 (Multi-Indicator-Scoring-Trading-Strategy.md). Scores Ichimoku, HMA
    stack, RSI, Stoch, CCI and MACD; enters long when ``ratingTotal+ratingOther+ratingMA``
    exceeds 1.1 and short below -1.1. ATR stop 3x and trail 5x/2x offset. Source
    ``period: 1d`` (empty security TF) → ``1-DAY-LAST-EXTERNAL``. Pine default
    ``Price=open`` for all indicator inputs.
    2026-08-18: score indicators use bar open (Pine ``Price`` default).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens (arming the ATR stop from that bar's close) only in ``on_position_closed``
    once flat with nothing pending. The source ATR stop/trail is kept and latches a
    reduce-only close until flat with nothing pending. After a restart the entry stop is
    unknown, so a position without stop state (or strategy position record) is closed.
    """

    def __init__(self, config: MultiIndicatorScoringAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prices: deque[float] = deque(maxlen=220)
        self._highs: deque[float] = deque(maxlen=60)
        self._lows: deque[float] = deque(maxlen=60)
        self._rsi = RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_rsi = 0.0
        self._prev_cci = 0.0
        self._prev_k = 0.0
        self._prev_d = 0.0
        self._k_hist: deque[float] = deque(maxlen=3)
        self._d_hist: deque[float] = deque(maxlen=3)
        self._prev_close_for_ichi = 0.0
        self._stop_price = 0.0
        self._trail_active = False
        self._entry_price = 0.0
        self._best_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Exit levels use the ATR before this bar updates it (source order).
        risk_hit = in_position and self._stop_hit(long=is_long, high=high, low=low, close=close)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            self._clear_exit_state()
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _stop_hit(self, *, long: bool, high: float, low: float, close: float) -> bool:
        if not self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # After a restart the entry ATR stop is unknown: close rather than hold unprotected.
            return True
        return self._manage_exit(long=long, high=high, low=low, close=close)

    def _open(self, side: OrderSide, price: float) -> None:
        self._arm_exit(long=side == OrderSide.BUY, entry=price)
        if not self._enter(side, price):
            self._clear_exit_state()

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_exit_state()
        if self._deferred_entry is None:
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

    def _arm_exit(self, *, long: bool, entry: float) -> None:
        atr_val = self._atr.value or 0.0
        mult = float(self.config.stop_atr_mult)
        self._entry_price = entry
        self._best_price = entry
        self._trail_active = False
        if long:
            self._stop_price = entry - mult * atr_val
        else:
            self._stop_price = entry + mult * atr_val

    def _clear_exit_state(self) -> None:
        self._stop_price = 0.0
        self._trail_active = False
        self._entry_price = 0.0
        self._best_price = 0.0

    def _manage_exit(self, *, long: bool, high: float, low: float, close: float) -> bool:
        atr_val = self._atr.value
        if atr_val is None or self._stop_price <= 0.0:
            return False
        trail_start = float(self.config.trail_atr_mult) * atr_val
        trail_offset = float(self.config.trail_offset_atr_mult) * atr_val
        if long:
            if high > self._best_price:
                self._best_price = high
            if not self._trail_active and self._best_price - self._entry_price >= trail_start:
                self._trail_active = True
            if self._trail_active:
                trail_stop = self._best_price - trail_offset
                if trail_stop > self._stop_price:
                    self._stop_price = trail_stop
            return low <= self._stop_price
        if low < self._best_price:
            self._best_price = low
        if not self._trail_active and self._entry_price - self._best_price >= trail_start:
            self._trail_active = True
        if self._trail_active:
            trail_stop = self._best_price + trail_offset
            if trail_stop < self._stop_price:
                self._stop_price = trail_stop
        return high >= self._stop_price

    def _donchian(self, length: int) -> tuple[float, float]:
        window_high = list(self._highs)[-length:]
        window_low = list(self._lows)[-length:]
        return min(window_low), max(window_high)

    def _calc_rating_ma(self, price: float) -> tuple[float, float]:
        cfg = self.config
        rating_ma = 0.0
        count = 0.0
        if cfg.use_hma:
            for length in (int(cfg.period_length), 20, 30, 50, 100, 200):
                hma_val = _hma(self._prices, length)
                if hma_val is None:
                    continue
                rating_ma += 0.0 if hma_val == price else (1.0 if price > hma_val else -1.0)
                count += 1.0
        if cfg.use_ichimoku and len(self._highs) >= 52 and len(self._lows) >= 52:
            c9_l, c9_h = self._donchian(9)
            b26_l, b26_h = self._donchian(26)
            l52_l, l52_h = self._donchian(52)
            conv = (c9_l + c9_h) / 2.0
            base = (b26_l + b26_h) / 2.0
            lead1 = (conv + base) / 2.0
            lead2 = (l52_l + l52_h) / 2.0
            prev_close = self._prev_close_for_ichi
            bull = (
                lead1 > lead2
                and price > lead1
                and price < base
                and prev_close < conv
                and price > conv
            )
            bear = (
                lead2 > lead1
                and price < lead2
                and price > base
                and prev_close > conv
                and price < conv
            )
            rating_ic = 1.0 if bull else (-1.0 if bear else 0.0)
            rating_ma += rating_ic
            count += 1.0
        return (rating_ma / count if count > 0.0 else 0.0), count

    def _calc_rating_other(self) -> tuple[float, float]:
        cfg = self.config
        rating_other = 0.0
        count = 0.0
        if cfg.use_rsi and self._rsi.initialized:
            rsi_val = float(self._rsi.value) * 100.0
            bull = rsi_val < 30.0 and self._prev_rsi < rsi_val
            bear = rsi_val > 70.0 and self._prev_rsi > rsi_val
            rating_other += 1.0 if bull else (-1.0 if bear else 0.0)
            count += 1.0
        if cfg.use_stoch and len(self._highs) >= 14:
            k, d = self._stoch()
            if k is not None and d is not None:
                bull = k < 20.0 and d < 20.0 and k > d and self._prev_k < self._prev_d
                bear = k > 80.0 and d > 80.0 and k < d and self._prev_k > self._prev_d
                rating_other += 1.0 if bull else (-1.0 if bear else 0.0)
                count += 1.0
                self._prev_k, self._prev_d = k, d
        if cfg.use_cci:
            cci_val = self._cci()
            if cci_val is not None:
                bull = cci_val < -100.0 and cci_val > self._prev_cci
                bear = cci_val > 100.0 and cci_val < self._prev_cci
                rating_other += 1.0 if bull else (-1.0 if bear else 0.0)
                count += 1.0
                self._prev_cci = cci_val
        if cfg.use_macd and self._macd_signal.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            signal_line = float(self._macd_signal.value)
            rating_other += 1.0 if macd_line > signal_line else -1.0
            count += 1.0
        return (rating_other / count if count > 0.0 else 0.0), count

    def _stoch(self) -> tuple[float | None, float | None]:
        highs = list(self._highs)[-14:]
        lows = list(self._lows)[-14:]
        close = self._prices[-1]
        highest = max(highs)
        lowest = min(lows)
        raw_k = 50.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._k_hist.append(raw_k)
        if len(self._k_hist) < 3:
            return None, None
        k = sum(self._k_hist) / 3.0
        self._d_hist.append(k)
        if len(self._d_hist) < 3:
            return None, None
        d = sum(self._d_hist) / 3.0
        return k, d

    def _cci(self) -> float | None:
        if len(self._prices) < 20:
            return None
        values = list(self._prices)[-20:]
        mean = sum(values) / len(values)
        dev = sum(abs(v - mean) for v in values) / len(values)
        if dev == 0.0:
            return 0.0
        return (values[-1] - mean) / (0.015 * dev)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._prev_close_for_ichi = self._prices[-1] if self._prices else price
        self._prices.append(price)
        self._highs.append(high)
        self._lows.append(low)
        self._rsi.update_raw(price)
        self._macd_fast.update_raw(price)
        self._macd_slow.update_raw(price)
        self._atr.update(high, low, close)
        if len(self._prices) < 200:
            return None
        if not (self._rsi.initialized and self._macd_fast.initialized and self._macd_slow.initialized):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        if self._atr.value is None:
            return None

        rating_ma, _ = self._calc_rating_ma(price)
        rating_other, _ = self._calc_rating_other()
        parts = [v for v in (rating_ma, rating_other) if v == v]
        rating_total = sum(parts) / len(parts) if parts else 0.0
        trade_signal = rating_total + rating_other + rating_ma
        threshold = float(self.config.min_signal_strength)
        long_sig = trade_signal > threshold
        short_sig = trade_signal < -threshold
        self._prev_rsi = float(self._rsi.value) * 100.0
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prices.clear()
        self._highs.clear()
        self._lows.clear()
        self._clear_exit_state()
        self._exit_pending = False
        self._deferred_entry = None
