from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.macd = 0.0
        self.signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.macd)
        if not self._signal.initialized:
            return
        self.signal = float(self._signal.value)
        self.initialized = True

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.macd = 0.0
        self.signal = 0.0
        self.initialized = False


class BbRsiMacdReverseBreakoutFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    macd_short_length: PositiveInt = 12
    macd_long_length: PositiveInt = 26
    macd_signal_smoothing: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60


class BbRsiMacdReverseBreakoutFlip(Strategy):
    """Bollinger breakout with RSI/MACD filters, entries reversed.

    FMZ index 5527 (逆向波动率突破策略Reverse-Volatility-Breakout-Strategy.md).
    Pine ``longCondition`` (upper-band cross + RSI>50 + MACD above signal) opens
    short; ``shortCondition`` opens long. Uses prior-bar band cross with current
    RSI/MACD. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-21: MACD uses EMA fast/slow/signal per Pine ``ta.macd``.
    """

    def __init__(self, config: BbRsiMacdReverseBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._macd = _MacdEmaSignal(
            int(config.macd_short_length),
            int(config.macd_long_length),
            int(config.macd_signal_smoothing),
        )
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._close_hist: deque[float] = deque(maxlen=3)
        self._upper_hist: deque[float] = deque(maxlen=3)
        self._lower_hist: deque[float] = deque(maxlen=3)
        self._entry_price = 0.0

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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        short_sig, long_sig = signals
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        high = bar.high.as_double()
        low = bar.low.as_double()
        stop = float(self.config.stop_loss_pct) / 100.0
        if is_long and self._entry_price > 0.0 and low <= self._entry_price * (1.0 - stop):
            self.close_all_positions(trade_id, reduce_only=True)
            self._entry_price = 0.0
            is_long = False
        elif is_short and self._entry_price > 0.0 and high >= self._entry_price * (1.0 + stop):
            self.close_all_positions(trade_id, reduce_only=True)
            self._entry_price = 0.0
            is_short = False
        if short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if self._enter(OrderSide.SELL, close):
                self._entry_price = close
        elif long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if self._enter(OrderSide.BUY, close):
                self._entry_price = close

    def _bb_bands(self) -> tuple[float, float] | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        mult = float(self.config.bb_multiplier)
        return basis + mult * deviation, basis - mult * deviation

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._macd.update(close)
        self._rsi.update(close)
        bands = self._bb_bands()
        if bands is None or not (self._macd.initialized and self._rsi.initialized):
            return None
        upper, lower = bands
        self._close_hist.append(close)
        self._upper_hist.append(upper)
        self._lower_hist.append(lower)
        short_sig = False
        long_sig = False
        if len(self._close_hist) >= 3:
            c1 = self._close_hist[-2]
            c2 = self._close_hist[-3]
            u1 = self._upper_hist[-2]
            u2 = self._upper_hist[-3]
            l1 = self._lower_hist[-2]
            l2 = self._lower_hist[-3]
            short_sig = (
                _crossed_over(c2, u2, c1, u1)
                and self._rsi.value > 50.0
                and self._macd.macd > self._macd.signal
            )
            long_sig = (
                _crossed_under(c2, l2, c1, l1)
                and self._rsi.value < 50.0
                and self._macd.macd < self._macd.signal
            )
        if not trade:
            return None
        return short_sig, long_sig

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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-macd-reverse-breakout-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-macd-reverse-breakout-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._close_hist.clear()
        self._upper_hist.clear()
        self._lower_hist.clear()
        self._entry_price = 0.0
