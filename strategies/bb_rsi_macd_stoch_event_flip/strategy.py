from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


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

    def reset(self) -> None:
        self._up = 0.0
        self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


class _MacdDelta:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self._fast = fast
        self._slow = slow
        self._signal = signal
        self.delta = 0.0
        self._prev_delta = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._prev_delta = self.delta
        self._fast_ema = _ema_next(self._fast_ema, close, self._fast)
        self._slow_ema = _ema_next(self._slow_ema, close, self._slow)
        macd = self._fast_ema - self._slow_ema
        self._signal_ema = _ema_next(self._signal_ema, macd, self._signal)
        self.delta = macd - self._signal_ema
        self.initialized = self._fast_ema is not None and self._slow_ema is not None

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_delta, 0.0, self.delta, 0.0)

    def bearish_cross(self) -> bool:
        return _crossed_under(self._prev_delta, 0.0, self.delta, 0.0)

    def reset(self) -> None:
        self._fast_ema = None
        self._slow_ema = None
        self._signal_ema = None
        self.delta = 0.0
        self._prev_delta = 0.0
        self.initialized = False


class _PineStoch:
    def __init__(self, length: int, smooth_k: int, smooth_d: int) -> None:
        self._length = length
        self._smooth_k = smooth_k
        self._smooth_d = smooth_d
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._raw_k: deque[float] = deque(maxlen=smooth_k)
        self._k_vals: deque[float] = deque(maxlen=smooth_d)
        self.k = 0.0
        self.d = 0.0
        self._prev_k = 0.0
        self._prev_d = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        self._prev_k = self.k
        self._prev_d = self.d
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._length:
            return
        hh = max(self._highs)
        ll = min(self._lows)
        raw = 100.0 * (close - ll) / (hh - ll) if hh != ll else 50.0
        self._raw_k.append(raw)
        if len(self._raw_k) < self._smooth_k:
            return
        self.k = sum(self._raw_k) / len(self._raw_k)
        self._k_vals.append(self.k)
        if len(self._k_vals) < self._smooth_d:
            return
        self.d = sum(self._k_vals) / len(self._k_vals)
        self.initialized = True

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_k, self._prev_d, self.k, self.d)

    def bearish_cross(self) -> bool:
        return _crossed_under(self._prev_k, self._prev_d, self.k, self.d)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._raw_k.clear()
        self._k_vals.clear()
        self.k = 0.0
        self.d = 0.0
        self._prev_k = 0.0
        self._prev_d = 0.0
        self.initialized = False


class BbRsiMacdStochEventFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stoch_length: PositiveInt = 14
    stoch_overbought: float = 80.0
    stoch_oversold: float = 20.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbRsiMacdStochEventFlip(Strategy):
    """Independent RSI/BB/Stoch/MACD event entries with flip.

    FMZ index 4442 (布林带RSIMACDStochastic多指标融合交易策略). Each indicator
    block fires its own ``strategy.entry`` long/short flip (RSI, BB cross, Stoch
    cross in OB/OS, MACD delta cross). Pine order preserved on each bar. Unused
    consecutive-bars and channel bounds omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-19: advance indicators before pending gate so inflight
    orders do not skip bar updates or crossover detection.
    """

    def __init__(self, config: BbRsiMacdStochEventFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _MacdDelta(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._stoch = _PineStoch(int(config.stoch_length), 3, 3)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_rsi: float | None = None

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

        if self._real_loss_exit(bar.close.as_double()):
            return

        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        prev_rsi = self._prev_rsi
        ready = self._advance(bar, trade=True)
        if ready is None:
            return

        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        bands = self._bands()
        if bands is None:
            return
        _, upper, lower = bands
        rsi = float(self._rsi.value)
        oversold = float(self.config.rsi_oversold)
        overbought = float(self.config.rsi_overbought)
        stoch_os = float(self.config.stoch_oversold)
        stoch_ob = float(self.config.stoch_overbought)

        def go_long() -> None:
            nonlocal is_long, is_short
            if not is_long:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    is_short = False
                self._enter(OrderSide.BUY, close)
                is_long = True

        def go_short() -> None:
            nonlocal is_long, is_short
            if not is_short:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    is_long = False
                self._enter(OrderSide.SELL, close)
                is_short = True

        if prev_rsi is not None:
            if _crossed_over(prev_rsi, oversold, rsi, oversold):
                go_long()
            if _crossed_under(prev_rsi, overbought, rsi, overbought):
                go_short()

        if prev_close is not None and prev_lower is not None and prev_upper is not None:
            if _crossed_over(prev_close, prev_lower, close, lower):
                go_long()
            if _crossed_under(prev_close, prev_upper, close, upper):
                go_short()

        if self._stoch.initialized:
            if self._stoch.bullish_cross() and self._stoch.k < stoch_os:
                go_long()
            if self._stoch.bearish_cross() and self._stoch.k > stoch_ob:
                go_short()

        if self._macd.initialized:
            if self._macd.bullish_cross():
                go_long()
            if self._macd.bearish_cross():
                go_short()

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._rsi.update(close)
        self._macd.update(close)
        self._stoch.update(high, low, close)
        bands = self._bands()
        if bands is None or not self._rsi.initialized:
            if bands is not None:
                _, upper, lower = bands
                self._prev_upper = upper
                self._prev_lower = lower
            self._prev_close = close
            self._prev_rsi = float(self._rsi.value) if self._rsi.initialized else None
            return None
        _, upper, lower = bands
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_rsi = float(self._rsi.value)
        if not trade:
            return None
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-macd-stoch-event-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-macd-stoch-event-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _real_loss_exit(self, close: float) -> bool:
        """Flatten after an adverse completed-bar move from the actual fill average."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        if self.portfolio.is_net_long(self.config.instrument_id) and close <= average * (
            1.0 - float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self.portfolio.is_net_short(self.config.instrument_id) and close >= average * (
            1.0 + float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._macd.reset()
        self._stoch.reset()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_rsi = None
