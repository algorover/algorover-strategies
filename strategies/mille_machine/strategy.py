from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


class MilleMachineConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    risk_fraction: PositiveFloat = 0.01
    atr_multiplier: PositiveFloat = 2.0
    baseline_length: PositiveInt = 50
    entry_length: PositiveInt = 46
    trail_long_length: PositiveInt = 5
    trail_short_length: PositiveInt = 2
    warmup_days: PositiveInt = 14


class _Ema:
    """Pine-compatible EMA seeded with an SMA of the requested length."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
        else:
            alpha = 2.0 / (self.length + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Wma:
    """Fixed-length weighted moving average with newest value weighted highest."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.length:
            return None
        denominator = self.length * (self.length + 1) / 2
        return sum(weight * item for weight, item in enumerate(self._values, 1)) / denominator

    def reset(self) -> None:
        self._values.clear()


class _HullMovingAverage:
    """Hull moving average matching Pine's WMA composition and rounded root length."""

    def __init__(self, length: int) -> None:
        self._half = _Wma(max(1, length // 2))
        self._full = _Wma(length)
        self._root = _Wma(max(1, round(sqrt(length))))

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)

    def reset(self) -> None:
        self._half.reset()
        self._full.reset()
        self._root.reset()


class _Atr:
    """Wilder ATR using the Pine true-range and RMA initialization rules."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
        else:
            self.value = ((self.length - 1) * self.value + true_range) / self.length
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self._previous_close = None
        self.value = None


class _SignalState:
    """Pure FMZ signal state; update returns long, short, ATR and trail values."""

    def __init__(
        self,
        baseline_length: int,
        entry_length: int,
        trail_long_length: int,
        trail_short_length: int,
    ) -> None:
        self._baseline_seed = _Ema(baseline_length)
        self._baseline_length = baseline_length
        self._baseline: float | None = None
        self._entry = _HullMovingAverage(entry_length)
        self._trail_long = _Ema(trail_long_length)
        self._trail_short = _Ema(trail_short_length)
        self._atr = _Atr(14)
        self._previous_baseline: float | None = None
        self._previous_entry: float | None = None
        self._previous_entry_delta: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool, float | None, float | None, float | None]:
        baseline_seed = self._baseline_seed.update(close)
        if baseline_seed is not None:
            if self._baseline is None:
                self._baseline = baseline_seed
            else:
                ratio = close / self._baseline if self._baseline != 0 else 1.0
                self._baseline += (close - self._baseline) / (
                    self._baseline_length * ratio**4
                )

        entry = self._entry.update(close)
        trail_long = self._trail_long.update(low)
        trail_short = self._trail_short.update(high)
        atr = self._atr.update(high, low, close)
        long_signal = short_signal = False
        if entry is not None and self._previous_entry is not None:
            delta = entry - self._previous_entry
            baseline_up = (
                self._baseline is not None
                and self._previous_baseline is not None
                and self._baseline > self._previous_baseline
            )
            baseline_down = (
                self._baseline is not None
                and self._previous_baseline is not None
                and self._baseline < self._previous_baseline
            )
            if self._previous_entry_delta is not None:
                long_signal = self._previous_entry_delta <= 0 < delta and baseline_up
                short_signal = self._previous_entry_delta >= 0 > delta and baseline_down
            self._previous_entry_delta = delta
        if entry is not None:
            self._previous_entry = entry
        if self._baseline is not None:
            self._previous_baseline = self._baseline
        return long_signal, short_signal, atr, trail_long, trail_short

    def reset(self) -> None:
        self.__init__(
            self._baseline_length,
            self._entry._full.length,
            self._trail_long.length,
            self._trail_short.length,
        )


def _stop_fraction(close: float, atr: float, multiplier: float) -> float:
    """Return the dynamic stop fraction from the original Pine expression."""
    return 1.0 - close / (close + atr * multiplier)


class MilleMachine(Strategy):
    """FMZ 361786 trend strategy with HMA turns and an ATR-scaled stop."""

    def __init__(self, config: MilleMachineConfig) -> None:
        super().__init__(config)
        if config.risk_fraction > 1.0:
            raise ValueError("risk_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            int(config.baseline_length),
            int(config.entry_length),
            int(config.trail_long_length),
            int(config.trail_short_length),
        )
        self._direction: OrderSide | None = None
        self._stop_price: float | None = None
        self._stop_order: Order | None = None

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
        long_signal, short_signal, atr, trail_long, trail_short = self._advance(
            bar,
            trade=True,
        )
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and self._direction == OrderSide.BUY:
            if short_signal:
                self._exit_position()
                return
            self._ratchet_stop(OrderSide.BUY, close, atr, trail_long)
            return
        if is_short and self._direction == OrderSide.SELL:
            if long_signal:
                self._exit_position()
                return
            self._ratchet_stop(OrderSide.SELL, close, atr, trail_short)
            return

        if not is_long and not is_short and not self._entry_pending():
            self._direction = None
            self._stop_price = None
            self._stop_order = None
            if atr is not None and long_signal:
                self._enter(OrderSide.BUY, close, atr, trail_long)
            elif atr is not None and short_signal:
                self._enter(OrderSide.SELL, close, atr, trail_short)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None, float | None, float | None]:
        result = self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if trade:
            return result
        return False, False, result[2], result[3], result[4]

    def _entry_pending(self) -> bool:
        stop_id = self._stop_order.client_order_id if self._stop_order is not None else None
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) + self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(order.client_order_id != stop_id for order in orders)

    def _enter(
        self,
        side: OrderSide,
        close: float,
        atr: float,
        trail_source: float | None,
    ) -> None:
        quantity = self._quantity(close, atr)
        if quantity is None:
            return
        stop_fraction = _stop_fraction(close, atr, float(self.config.atr_multiplier))
        initial_stop = close * (1.0 - stop_fraction if side == OrderSide.BUY else 1.0 + stop_fraction)
        self._stop_price = self._candidate_stop(side, initial_stop, stop_fraction, trail_source)
        self._direction = side
        entry = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY,
            quantity=quantity,
            trigger_price=self.instrument.make_price(self._stop_price),
            reduce_only=True,
        )
        self._stop_order = stop
        self.submit_order(entry)
        self.submit_order(stop)

    def _quantity(self, close: float, atr: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        stop_fraction = _stop_fraction(close, atr, float(self.config.atr_multiplier))
        raw = balance.as_double() * float(self.config.risk_fraction) / (
            stop_fraction * close * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    @staticmethod
    def _candidate_stop(
        side: OrderSide,
        current: float,
        stop_fraction: float,
        trail_source: float | None,
    ) -> float:
        if trail_source is None:
            return current
        candidate = trail_source * (
            1.0 - stop_fraction if side == OrderSide.BUY else 1.0 + stop_fraction
        )
        return max(current, candidate) if side == OrderSide.BUY else min(current, candidate)

    def _ratchet_stop(
        self,
        side: OrderSide,
        close: float,
        atr: float | None,
        trail_source: float | None,
    ) -> None:
        if atr is None or self._stop_price is None or self._stop_order is None:
            return
        stop_fraction = _stop_fraction(close, atr, float(self.config.atr_multiplier))
        new_stop = self._candidate_stop(side, self._stop_price, stop_fraction, trail_source)
        if new_stop == self._stop_price:
            return
        self._stop_price = new_stop
        self.modify_order(
            self._stop_order,
            trigger_price=self.instrument.make_price(new_stop),
        )

    def _exit_position(self) -> None:
        if self._stop_order is not None:
            self.cancel_order(self._stop_order)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._direction = None
        self._stop_price = None
        self._stop_order = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._direction = None
        self._stop_price = None
        self._stop_order = None
