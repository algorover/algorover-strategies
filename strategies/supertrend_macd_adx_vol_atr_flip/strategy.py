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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-macd-adx-vol-atr-flip"


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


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


class SupertrendMacdAdxVolAtrFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    supertrend_atr_length: PositiveInt = 8
    supertrend_factor: PositiveFloat = 3.5
    macd_fast: PositiveInt = 10
    macd_slow: PositiveInt = 21
    macd_signal: PositiveInt = 7
    adx_length: PositiveInt = 18
    adx_threshold: PositiveFloat = 28.0
    volume_ma_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.8
    atr_stop_length: PositiveInt = 14
    atr_stop_multiplier: PositiveFloat = 2.2
    divergence_lookback: PositiveInt = 5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendMacdAdxVolAtrFlip(Strategy):
    """SuperTrend with MACD, ADX, volume, triple-divergence filter, and ATR stop.

    FMZ index 5751 (Advanced-Quantitative-Trading-Strategy-Multi-Dimensional-Super-Trend-
    ATR-Dynamic-Tracking-System.md). Long when SuperTrend bullish, MACD hist > 0, ADX strong,
    bullish candle, volume spike, and no triple bearish divergence; short when SuperTrend
    bearish with mirrored filters and triple divergence present. ATR trailing stop from entry;
    close on SuperTrend reversal. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The ATR stop fixed at entry is the loss exit; a stop hit cancels
    open orders and closes reduce-only, latched until flat with nothing pending. An
    open position without stop state (for example after a restart) is closed through
    the same latch because the entry-bar ATR distance cannot be rebuilt.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    ATR stop exit latch and restart protection.
    """

    def __init__(self, config: SupertrendMacdAdxVolAtrFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_stop_multiplier < 0.1:
            raise ValueError("atr_stop_multiplier must be at least 0.1")
        lb = int(config.divergence_lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._st_atr = AverageTrueRange(int(config.supertrend_atr_length), ma_type=MovingAverageType.WILDER)
        self._stop_atr = AverageTrueRange(int(config.atr_stop_length), ma_type=MovingAverageType.WILDER)
        self._rsi = _WilderRsi(14)
        self._highs: deque[float] = deque(maxlen=lb + 1)
        self._rsi_vals: deque[float] = deque(maxlen=lb + 1)
        self._hist_vals: deque[float] = deque(maxlen=lb + 1)
        self._vols: deque[float] = deque(maxlen=lb + 1)
        self._vol_window: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._supertrend_upper: float | None = None
        self._supertrend_lower: float | None = None
        self._supertrend_direction: int | None = None
        self._previous_supertrend: float | None = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = (
            in_position
            and not self._exit_pending
            and self._stop_breached(is_long=is_long, high=high, low=low)
        )

        long_entry, short_entry = self._advance(bar, trade=True)
        direction = self._supertrend_direction
        if self._exit_pending or stop_hit:
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        closing = False
        if is_long and direction is not None and direction > 0:
            closing, is_long = True, False
        if is_short and direction is not None and direction < 0:
            closing, is_short = True, False

        close = bar.close.as_double()
        atr_val = float(self._stop_atr.value) if self._stop_atr.initialized else 0.0
        distance = atr_val * float(self.config.atr_stop_multiplier)
        entry = None
        if long_entry and not is_long:
            entry = (OrderSide.BUY, close, close - distance)
        elif short_entry and not is_short:
            entry = (OrderSide.SELL, close, close + distance)
        if closing or (entry is not None and (is_long or is_short)):
            # Close first; any new side opens only once actually flat with nothing pending.
            self._stop_price = 0.0
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float) -> None:
        if self._enter(side, price):
            self._stop_price = stop

    def _stop_breached(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            # Open position without stop state (e.g. after a restart): exit, never hold
            # unprotected.
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close

        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._st_atr.update_raw(high, low, close)
        self._stop_atr.update_raw(high, low, close)
        self._rsi.update(close)

        if not all(
            x.initialized
            for x in (self._macd_fast, self._macd_slow, self._st_atr, self._stop_atr, self._rsi)
        ):
            self._update_supertrend(high, low, close)
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return False, False

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._update_supertrend(high, low, close)
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return False, False

        hist = macd_line - float(self._macd_signal.value)
        adx = self._update_adx(high, low, close)
        self._update_supertrend(high, low, close)
        direction = self._supertrend_direction

        self._highs.append(high)
        self._rsi_vals.append(self._rsi.value)
        self._hist_vals.append(hist)
        self._vols.append(volume)
        self._vol_window.append(volume)

        vol_len = int(self.config.volume_ma_length)
        if adx is None or direction is None or len(self._vol_window) < vol_len:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return False, False

        vol_ma = sum(self._vol_window) / vol_len
        vol_valid = volume > vol_ma * float(self.config.volume_multiplier)
        lb = int(self.config.divergence_lookback)
        triple_div = False
        if len(self._highs) >= lb + 1:
            highs = list(self._highs)
            price_high_prev = max(highs[-(lb + 1) : -1])
            rsi_high_prev = max(list(self._rsi_vals)[-(lb + 1) : -1])
            macd_high_prev = max(list(self._hist_vals)[-(lb + 1) : -1])
            vol_high_prev = max(list(self._vols)[-(lb + 1) : -1])
            triple_div = (
                high >= price_high_prev
                and self._rsi.value < rsi_high_prev
                and hist < macd_high_prev
                and volume < vol_high_prev
            )

        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        if not trade:
            return False, False

        long_cond = (
            direction < 0
            and hist > 0.0
            and adx > float(self.config.adx_threshold)
            and close > open_
            and vol_valid
            and not triple_div
        )
        short_cond = (
            direction > 0
            and hist < 0.0
            and adx > float(self.config.adx_threshold)
            and close < open_
            and vol_valid
            and triple_div
        )
        return long_cond, short_cond

    def _update_adx(self, high: float, low: float, close: float) -> float | None:
        period = int(self.config.adx_length)
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close
        if prev_high is None or prev_low is None or prev_close is None:
            return None
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        plus_dm = max(high - prev_high, 0.0) if high - prev_high > prev_low - low else 0.0
        minus_dm = max(prev_low - low, 0.0) if prev_low - low > high - prev_high else 0.0
        self._tr_rma = _rma_step(self._tr_rma, tr, period)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, period)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, period)
        if self._tr_rma is None or self._tr_rma == 0.0:
            return None
        plus_di = 100.0 * (self._plus_rma or 0.0) / self._tr_rma
        minus_di = 100.0 * (self._minus_rma or 0.0) / self._tr_rma
        denom = plus_di + minus_di
        if denom == 0.0:
            return None
        dx = 100.0 * abs(plus_di - minus_di) / denom
        self._adx_rma = _rma_step(self._adx_rma, dx, period)
        return self._adx_rma

    def _update_supertrend(self, high: float, low: float, close: float) -> None:
        if not self._st_atr.initialized:
            return
        atr = float(self._st_atr.value)
        factor = float(self.config.supertrend_factor)
        midpoint = (high + low) / 2.0
        basic_upper = midpoint + factor * atr
        basic_lower = midpoint - factor * atr
        prev_upper = self._supertrend_upper
        prev_lower = self._supertrend_lower
        prev_close = self._prev_close
        if prev_upper is None or prev_close is None or prev_close > prev_upper:
            upper = basic_upper
        else:
            upper = min(basic_upper, prev_upper)
        if prev_lower is None or prev_close is None or prev_close < prev_lower:
            lower = basic_lower
        else:
            lower = max(basic_lower, prev_lower)

        if self._supertrend_direction is None or prev_upper is None:
            direction = 1
        elif self._previous_supertrend == prev_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self._supertrend_upper = upper
        self._supertrend_lower = lower
        self._supertrend_direction = direction
        st_line = lower if direction < 0 else upper
        self._previous_supertrend = st_line

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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
        self._plus_rma = None
        self._minus_rma = None
        self._tr_rma = None
        self._adx_rma = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._supertrend_upper = None
        self._supertrend_lower = None
        self._supertrend_direction = None
        self._previous_supertrend = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._rsi_vals.clear()
        self._hist_vals.clear()
        self._vols.clear()
        self._vol_window.clear()
