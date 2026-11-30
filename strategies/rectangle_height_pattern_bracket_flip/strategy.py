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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rectangle-height-pattern-bracket-flip"

class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._prev_close: float | None = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._pending_gains: list[float] = []
        self._pending_losses: list[float] = []
        self.value = 50.0
        self._ready = False

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        change = close - self._prev_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._prev_close = close
        if not self._ready:
            self._pending_gains.append(gain)
            self._pending_losses.append(loss)
            if len(self._pending_gains) < self._period:
                return
            self._avg_gain = sum(self._pending_gains) / self._period
            self._avg_loss = sum(self._pending_losses) / self._period
            self._pending_gains.clear()
            self._pending_losses.clear()
            self._ready = True
        else:
            self._avg_gain = (self._avg_gain * (self._period - 1) + gain) / self._period
            self._avg_loss = (self._avg_loss * (self._period - 1) + loss) / self._period
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self._prev_close = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._pending_gains.clear()
        self._pending_losses.clear()
        self.value = 50.0
        self._ready = False


class RectangleHeightPatternBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 45
    primary_height_percent: PositiveFloat = 5.0
    correction_height_percent: PositiveFloat = 2.2
    min_pattern_bars: PositiveInt = 5
    max_pattern_bars: PositiveInt = 14
    use_volume: bool = False
    use_rsi: bool = True
    rsi_period: PositiveInt = 23
    rsi_overbought: PositiveInt = 55
    rsi_oversold: PositiveInt = 50
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RectangleHeightPatternBracketFlip(Strategy):
    """Rectangle height pattern entries with RSI filter and height-based brackets.

    FMZ index 4948 (Similar-Rectangle-Height-Pattern-Quantitative-Strategy.md). Detects
    bullish/bearish rectangles and corrections versus SMA-scaled primary/correction heights
    (20% tolerance), optional RSI and volume filters, and sets stop/limit from correction
    and primary heights at entry. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-20: SMA lookback window, historical RSI, correction trend offset fixed.

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` 0.3 of initial capital x leverage 1 replaces the
    account-balance ``notional_fraction`` 0.3). The existing correction-height
    stop and primary-height target are kept; a bracket exit or reversal closes
    reduce-only first and any signal entry (with its new brackets) opens only
    once flat with nothing pending. An open position without bracket state
    (e.g. after a restart) cancels open orders and latches reduce-only closes
    until flat.
    """

    def __init__(self, config: RectangleHeightPatternBracketFlipConfig) -> None:
        super().__init__(config)
        if config.min_pattern_bars > config.max_pattern_bars:
            raise ValueError("min_pattern_bars must be <= max_pattern_bars")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.correction_height_percent < 0.01:
            raise ValueError("correction_height_percent must be at least 0.01")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = int(config.lookback_period) + int(config.max_pattern_bars) + 8
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._volumes: deque[float] = deque(maxlen=cap)
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._rsi_history: deque[float] = deque(maxlen=cap)
        self._stop_price = 0.0
        self._tp_price = 0.0
        self._side: str = "flat"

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        bracket_exit = False
        missing_brackets = (is_long or is_short) and (self._stop_price <= 0.0 or self._tp_price <= 0.0)
        if (is_long or is_short) and not missing_brackets:
            bracket_exit = self._bracket_hit(high=high, low=low, long=is_long)

        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._exit_pending or missing_brackets:
            self._latch_exit()
            return

        close = bar.close.as_double()
        primary_h, correction_h = self._heights()
        if bracket_exit:
            self._reset_brackets()
            if self._has_pending():
                return
            if buy_sig:
                self._reverse(OrderSide.BUY, close, close - correction_h, close + primary_h)
            elif sell_sig:
                self._reverse(OrderSide.SELL, close, close + correction_h, close - primary_h)
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending() or (not buy_sig and not sell_sig):
            return

        if buy_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close, close - correction_h, close + primary_h)
            else:
                self._open(OrderSide.BUY, close, close - correction_h, close + primary_h)
        elif sell_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close, close + correction_h, close - primary_h)
            else:
                self._open(OrderSide.SELL, close, close + correction_h, close - primary_h)

    def _open(self, side: OrderSide, price: float, stop: float, target: float) -> bool:
        """Arm the entry brackets and submit a managed opening order."""
        self._stop_price = stop
        self._tp_price = target
        self._side = "long" if side == OrderSide.BUY else "short"
        if self._enter(side, price):
            return True
        self._reset_brackets()
        return False

    def _reverse(self, side: OrderSide, price: float, stop: float, target: float) -> None:
        """Close the current side reduce-only; the new side opens only once flat."""
        self._reset_brackets()
        self._deferred_entry = (side, price, stop, target)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open a deferred entry only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, target = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._open(side, price, stop, target)

    def _heights(self) -> tuple[float, float]:
        lookback = int(self.config.lookback_period)
        closes = list(self._closes)
        if len(closes) < lookback:
            return 0.0, 0.0
        avg_price = sum(closes[-lookback:]) / lookback
        primary = avg_price * float(self.config.primary_height_percent) / 100.0
        correction = avg_price * float(self.config.correction_height_percent) / 100.0
        return primary, correction

    def _pattern_width(self, lows: list[float], highs: list[float], *, bullish: bool) -> int:
        if bullish:
            anchor = min(lows)
            target = max(highs)
            anchor_idx = lows.index(anchor)
            target_idx = max(i for i, h in enumerate(highs) if h == target)
        else:
            anchor = max(highs)
            target = min(lows)
            anchor_idx = highs.index(anchor)
            target_idx = min(i for i, l in enumerate(lows) if l == target)
        return abs(target_idx - anchor_idx) + 1

    def _bullish_pattern(self, idx: int, primary_h: float) -> bool:
        n = len(self._closes)
        end = n - 1 - idx
        start = end - int(self.config.min_pattern_bars) + 1
        if start < 0:
            return False
        lows = list(self._lows)[start : end + 1]
        highs = list(self._highs)[start : end + 1]
        lowest = min(lows)
        high_after = max(highs)
        height = high_after - lowest
        if abs(height - primary_h) > primary_h * 0.2:
            return False
        width = self._pattern_width(lows, highs, bullish=True)
        if width < int(self.config.min_pattern_bars) or width > int(self.config.max_pattern_bars):
            return False
        if self.config.use_volume:
            vol_avg = sum(self._volumes) / len(self._volumes)
            if list(self._volumes)[end] <= vol_avg:
                return False
        if self.config.use_rsi and self._rsi.initialized:
            rsi_hist = self._rsi_at(end)
            if rsi_hist is None or rsi_hist >= float(self.config.rsi_oversold):
                return False
        return True

    def _bearish_pattern(self, idx: int, primary_h: float) -> bool:
        n = len(self._closes)
        end = n - 1 - idx
        start = end - int(self.config.min_pattern_bars) + 1
        if start < 0:
            return False
        lows = list(self._lows)[start : end + 1]
        highs = list(self._highs)[start : end + 1]
        highest = max(highs)
        low_after = min(lows)
        height = highest - low_after
        if abs(height - primary_h) > primary_h * 0.2:
            return False
        width = self._pattern_width(lows, highs, bullish=False)
        if width < int(self.config.min_pattern_bars) or width > int(self.config.max_pattern_bars):
            return False
        if self.config.use_volume:
            vol_avg = sum(self._volumes) / len(self._volumes)
            if list(self._volumes)[end] <= vol_avg:
                return False
        if self.config.use_rsi and self._rsi.initialized:
            rsi_hist = self._rsi_at(end)
            if rsi_hist is None or rsi_hist <= float(self.config.rsi_overbought):
                return False
        return True

    def _bullish_correction(self, idx: int, correction_h: float) -> bool:
        n = len(self._closes)
        end = n - 1 - idx
        start = end - int(self.config.min_pattern_bars) + 1
        if start < 0:
            return False
        lows = list(self._lows)[start : end + 1]
        highs = list(self._highs)[start : end + 1]
        high_before = max(highs)
        low_during = min(lows)
        size = high_before - low_during
        if abs(size - correction_h) > correction_h * 0.2:
            return False
        width = self._pattern_width(lows, highs, bullish=True)
        half_min = int(self.config.min_pattern_bars) // 2
        half_max = int(self.config.max_pattern_bars) // 2
        if width < half_min or width > half_max:
            return False
        closes = list(self._closes)
        lookback = int(self.config.lookback_period)
        past_end = end - int(self.config.min_pattern_bars)
        if past_end < lookback - 1:
            return False
        sma_now = sum(closes[end - lookback + 1 : end + 1]) / lookback
        sma_past = sum(closes[past_end - lookback + 1 : past_end + 1]) / lookback
        return sma_now > sma_past

    def _bearish_correction(self, idx: int, correction_h: float) -> bool:
        n = len(self._closes)
        end = n - 1 - idx
        start = end - int(self.config.min_pattern_bars) + 1
        if start < 0:
            return False
        lows = list(self._lows)[start : end + 1]
        highs = list(self._highs)[start : end + 1]
        low_before = min(lows)
        high_during = max(highs)
        size = high_during - low_before
        if abs(size - correction_h) > correction_h * 0.2:
            return False
        width = self._pattern_width(lows, highs, bullish=False)
        half_min = int(self.config.min_pattern_bars) // 2
        half_max = int(self.config.max_pattern_bars) // 2
        if width < half_min or width > half_max:
            return False
        closes = list(self._closes)
        lookback = int(self.config.lookback_period)
        past_end = end - int(self.config.min_pattern_bars)
        if past_end < lookback - 1:
            return False
        sma_now = sum(closes[end - lookback + 1 : end + 1]) / lookback
        sma_past = sum(closes[past_end - lookback + 1 : past_end + 1]) / lookback
        return sma_now < sma_past

    def _rsi_at(self, end: int) -> float | None:
        if end < int(self.config.rsi_period) - 1:
            return None
        return list(self._rsi_history)[end]

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._closes.append(close)
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._volumes.append(bar.volume.as_double())
        self._rsi.update(close)
        self._rsi_history.append(self._rsi.value)

        if len(self._closes) < int(self.config.lookback_period):
            return False, False

        primary_h, correction_h = self._heights()
        buy_sig = sell_sig = False
        for i in range(4):
            if self._bullish_pattern(i, primary_h) or (i > 0 and self._bullish_correction(i, correction_h)):
                buy_sig = True
                break
        for i in range(4):
            if self._bearish_pattern(i, primary_h) or (i > 0 and self._bearish_correction(i, correction_h)):
                sell_sig = True
                break

        if not trade:
            return False, False
        return buy_sig, sell_sig

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._stop_price <= 0.0 or self._tp_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._tp_price
        return high >= self._stop_price or low <= self._tp_price

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._tp_price = 0.0
        self._side = "flat"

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
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self._reset_brackets()
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._rsi.reset()
        self._rsi_history.clear()
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
