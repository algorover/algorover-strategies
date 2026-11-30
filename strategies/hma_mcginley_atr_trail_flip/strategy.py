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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "hma-mcginley-atr-trail-flip"


def _wma_last(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def _pine_hma(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_len = max(1, round(sqrt(length)))
    if len(values) < length:
        return None
    raw_series: list[float] = []
    items = list(values)
    for end in range(length, len(items) + 1):
        segment = items[end - length : end]
        seg_deque: deque[float] = deque(segment, maxlen=length)
        wma_half = _wma_last(seg_deque, half)
        wma_full = _wma_last(seg_deque, length)
        if wma_half is None or wma_full is None:
            continue
        raw_series.append(2.0 * wma_half - wma_full)
    if len(raw_series) < sqrt_len:
        return None
    tail = deque(raw_series[-sqrt_len:], maxlen=sqrt_len)
    return _wma_last(tail, sqrt_len)


class HmaMcginleyAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_hma_length: PositiveInt = 46
    baseline_mcg_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    trail_long_ema_length: PositiveInt = 5
    trail_short_ema_length: PositiveInt = 2
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class HmaMcginleyAtrTrailFlip(Strategy):
    """HMA slope entries with McGinley baseline filter and ATR ratcheting trail.

    FMZ index 5499 (运用Hull移动平均线均势跟踪策略Momentum-Tracking-Strategy.md).
    Long on ``crossover(EI, EI[1])`` with rising McGinley baseline; short on
    ``crossunder(EI, EI[1])`` with falling baseline; ATR-scaled initial stop and
    EMA-of-extreme trail; ``UseTC`` closes on opposite HMA slope. Confirmation
    filter defaults off. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Strategy Refactor V3: the shared managed capital-fraction decision with the Runtime
    exposure snapshot replaces Pine percent-of-equity risk sizing; entries still open only
    when flat. Stop/trail state is recorded only for a submitted entry; after a restart
    without recorded state the ATR stop is rebuilt from ``avg_px_open``, and a net
    position without a strategy position record is closed. Stop exits latch (cancel open
    orders, keep closing reduce-only) until flat with nothing pending.
    2026-08-21 review: feed indicators before trail/stop so current-bar EMA/ATR
    match Pine ``TrailingSource*`` / ``atr(14)`` on the same bar.
    """

    def __init__(self, config: HmaMcginleyAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.atr_multiplier <= 20.0:
            raise ValueError("atr_multiplier must be between 0.1 and 20")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        maxlen = max(int(config.entry_hma_length) * 3, int(config.baseline_mcg_length) + 8)
        self._closes: deque[float] = deque(maxlen=maxlen)
        self._lows: deque[float] = deque(maxlen=int(config.trail_long_ema_length) + 2)
        self._highs: deque[float] = deque(maxlen=int(config.trail_short_ema_length) + 2)
        self._mcg_seed = ExponentialMovingAverage(int(config.baseline_mcg_length))
        self._mcg_value: float | None = None
        self._prev_mcg: float | None = None
        self._prev_hma: float | None = None
        self._prev_prev_hma: float | None = None
        self._atr = AverageTrueRange(int(config.atr_length))
        self._trail_long = ExponentialMovingAverage(int(config.trail_long_ema_length))
        self._trail_short = ExponentialMovingAverage(int(config.trail_short_ema_length))
        self._stop_price = 0.0
        self._is_long = False
        self._is_short = False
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
            hma_val = self._feed_indicators(data)
            self._commit_indicator_prevs(hma_val)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        hma_val = self._feed_indicators(bar)
        in_position = is_long or is_short
        stop_hit = False
        if in_position and not self._exit_pending:
            if self._rebuild_stop_if_missing(is_long=is_long):
                stop_hit = True
            else:
                self._ratchet_trail(bar, close)
                stop_hit = (is_long and low <= self._stop_price) or (
                    is_short and high >= self._stop_price
                )
        if self._exit_pending or stop_hit:
            self._clear_state()
            if self._latch_exit(in_position):
                self._commit_indicator_prevs(hma_val)
                return
            is_long = is_short = False
        signals = self._compute_signals(hma_val)
        self._commit_indicator_prevs(hma_val)
        if signals is None or self._has_pending():
            return
        if signals["exit_long"] and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_state()
            is_long = False
        elif signals["exit_short"] and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_state()
            is_short = False
        if not self.portfolio.is_flat(trade_id):
            return
        sl_frac = self._sl_fraction(close)
        if signals["enter_long"] and self.config.allow_long:
            if self._enter(OrderSide.BUY, close):
                self._is_long = True
                self._stop_price = close * (1.0 - sl_frac)
        elif signals["enter_short"] and self.config.allow_short:
            if self._enter(OrderSide.SELL, close):
                self._is_short = True
                self._stop_price = close * (1.0 + sl_frac)

    def _rebuild_stop_if_missing(self, *, is_long: bool) -> bool:
        """Rebuild missing stop state from ``avg_px_open``; True means exit immediately."""
        if self._stop_price > 0.0 and self._is_long == is_long and self._is_short != is_long:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl_frac = self._sl_fraction(entry)
        self._is_long = is_long
        self._is_short = not is_long
        self._stop_price = entry * (1.0 - sl_frac) if is_long else entry * (1.0 + sl_frac)
        return False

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

    def _sl_fraction(self, close: float) -> float:
        if not self._atr.initialized or close <= 0.0:
            return 0.02
        x_atr = float(self._atr.value) * float(self.config.atr_multiplier)
        return max(0.0, 1.0 - close / (close + x_atr))

    def _ratchet_trail(self, bar: Bar, close: float) -> None:
        if not self._trail_long.initialized or not self._trail_short.initialized:
            return
        sl_frac = self._sl_fraction(close)
        if self._is_long:
            trail = float(self._trail_long.value) * (1.0 - sl_frac)
            if trail > self._stop_price:
                self._stop_price = trail
        elif self._is_short:
            trail = float(self._trail_short.value) * (1.0 + sl_frac)
            if self._stop_price <= 0.0 or trail < self._stop_price:
                self._stop_price = trail

    def _feed_indicators(self, bar: Bar) -> float | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._closes.append(close)
        self._lows.append(low)
        self._highs.append(high)
        self._atr.update_raw(high, low, close)
        self._trail_long.update_raw(low)
        self._trail_short.update_raw(high)
        self._mcg_seed.update_raw(close)
        if self._mcg_seed.initialized:
            if self._mcg_value is None:
                self._mcg_value = float(self._mcg_seed.value)
            else:
                length = int(self.config.baseline_mcg_length)
                ratio = close / self._mcg_value if self._mcg_value != 0.0 else 1.0
                self._mcg_value += (close - self._mcg_value) / (length * (ratio**4))
        return _pine_hma(self._closes, int(self.config.entry_hma_length))

    def _commit_indicator_prevs(self, hma_val: float | None) -> None:
        if hma_val is not None:
            self._prev_prev_hma = self._prev_hma
            self._prev_hma = hma_val
        if self._mcg_value is not None:
            self._prev_mcg = self._mcg_value

    def _compute_signals(self, hma_val: float | None) -> dict[str, bool] | None:
        if (
            self._mcg_value is None
            or self._prev_mcg is None
            or hma_val is None
            or self._prev_hma is None
            or self._prev_prev_hma is None
        ):
            return None
        mcg_rising = self._mcg_value / self._prev_mcg > 1.0
        mcg_falling = self._mcg_value / self._prev_mcg < 1.0
        hma_rising = self._prev_hma <= self._prev_prev_hma and hma_val > self._prev_hma
        hma_falling = self._prev_hma >= self._prev_prev_hma and hma_val < self._prev_hma
        return {
            "enter_long": hma_rising and mcg_rising,
            "enter_short": hma_falling and mcg_falling,
            "exit_long": self._is_long and hma_falling,
            "exit_short": self._is_short and hma_rising,
        }

    def _clear_state(self) -> None:
        self._is_long = False
        self._is_short = False
        self._stop_price = 0.0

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
        self._closes.clear()
        self._lows.clear()
        self._highs.clear()
        self._mcg_seed.reset()
        self._atr.reset()
        self._trail_long.reset()
        self._trail_short.reset()
        self._mcg_value = None
        self._prev_mcg = None
        self._prev_hma = None
        self._prev_prev_hma = None
        self._clear_state()
        self._exit_pending = False
