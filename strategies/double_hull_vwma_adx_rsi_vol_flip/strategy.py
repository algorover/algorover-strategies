from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _sma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    return sum(window) / period


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


def _vwma(closes: deque[float], volumes: deque[float], period: int) -> float | None:
    if len(closes) < period or len(volumes) < period:
        return None
    close_window = list(closes)[-period:]
    vol_window = list(volumes)[-period:]
    vol_sum = sum(vol_window)
    if vol_sum == 0.0:
        return None
    return sum(c * v for c, v in zip(close_window, vol_window)) / vol_sum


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
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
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


STRATEGY_SLUG = "double-hull-vwma-adx-rsi-vol-flip"


class DoubleHullVwmaAdxRsiVolFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 3
    vwma_period: PositiveInt = 3
    base_wma_period: PositiveInt = 75
    rsi_period: PositiveInt = 14
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    volume_lookback: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DoubleHullVwmaAdxRsiVolFlip(Strategy):
    """Double Hull diff cross with VWMA, ADX, RSI and volume filters.

    FMZ index 4203 (Multi-Moving-Average-Trading-System-with-Momentum-and-Volume-
    Confirmation-Quantitative-Trend-Strategy.md). Long when n1>n2, close above
    VWMA, ADX>threshold, RSI 30-70, and volume above SMA lookback; short mirror.
    Base WMA(75) is plot-only in source. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Review 2026-08-18: volume filter uses SMA
    (``ta.sma``), not WMA.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (``order_fraction`` replaces the old balance-based
    ``notional_fraction``). An opposite signal closes the open position reduce-only
    first and defers the new side until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DoubleHullVwmaAdxRsiVolFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(config.base_wma_period, config.vwma_period) * 4 + 20
        self._closes: deque[float] = deque(maxlen=history)
        self._volumes: deque[float] = deque(maxlen=history)
        self._diff_hist: deque[float] = deque(maxlen=history)
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._adx = _AdxOnly(int(config.adx_period))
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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._risk_guard(bar.high.as_double(), bar.low.as_double()):
            return
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        if state["long"] and not self.portfolio.is_net_long(trade_id):
            self._open_when_flat(OrderSide.BUY, close)
        elif state["short"] and not self.portfolio.is_net_short(trade_id):
            self._open_when_flat(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        self._rsi.update_raw(close)
        self._adx.update(high, low, close)

        keh = int(self.config.hull_period)
        half = max(1, round(keh / 2))
        sqrt_k = max(1, round(math.sqrt(keh)))
        vw_period = int(self.config.vwma_period)
        vol_lb = int(self.config.volume_lookback)

        if len(self._closes) < keh + sqrt_k + 2:
            return None

        n2ma = _wma(self._closes, half)
        nma = _wma(self._closes, keh)
        if n2ma is None or nma is None:
            return None
        diff = 2.0 * n2ma - nma
        self._diff_hist.append(diff)

        lag_closes = deque(list(self._closes)[:-1], maxlen=len(self._closes))
        n2ma_lag = _wma(lag_closes, half)
        nma_lag = _wma(lag_closes, keh)
        if n2ma_lag is None or nma_lag is None:
            return None
        diff_lag = 2.0 * n2ma_lag - nma_lag

        n1 = _wma(self._diff_hist, sqrt_k)
        diff_lag_hist = deque(list(self._diff_hist)[:-1], maxlen=len(self._diff_hist))
        n2 = _wma(diff_lag_hist, sqrt_k)
        if n1 is None or n2 is None:
            return None

        rvwma = _vwma(self._closes, self._volumes, vw_period)
        if rvwma is None:
            return None

        if not self._rsi.initialized or not self._adx.initialized:
            return None

        rsi_val = float(self._rsi.value) * 100.0
        rsi_ok = 30.0 < rsi_val < 70.0
        trend_strong = self._adx.adx > float(self.config.adx_threshold)

        vol_sma = _sma(self._volumes, vol_lb)
        if vol_sma is None:
            return None
        high_volume = volume > vol_sma

        long_sig = (
            n1 > n2
            and close > rvwma
            and trend_strong
            and rsi_ok
            and high_volume
        )
        short_sig = (
            n1 < n2
            and close < rvwma
            and trend_strong
            and rsi_ok
            and high_volume
        )
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _risk_guard(self, high: float, low: float) -> bool:
        """Apply the loss exit and exit latch; True while an exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open_when_flat(self, side: OrderSide, price: float) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, price)
            return
        self._deferred_entry = (side, price)
        if not self._has_pending():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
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
        self._closes.clear()
        self._volumes.clear()
        self._diff_hist.clear()
        self._rsi.reset()
        self._adx.reset()
        self._exit_pending = False
        self._deferred_entry = None
