from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _EntrySignal:
    """Describe one Pine entry call as side, quantity multiplier, and lot key."""

    side: int
    multiplier: int
    lot_key: str


class IncrementalOrderSizeFibonacciRetracementTrendFollowingConfig(
    StrategyConfig,
    frozen=True,
):
    """Configuration preserving the representable FMZ inputs and constants."""

    instrument_id: InstrumentId
    bar_type: BarType
    use_heikin_ashi: bool = False
    stdev_multiplier: PositiveFloat = 3.0
    pivot_length: PositiveInt = 14
    z_index: PositiveInt = 100
    fibonacci_percent: float = 0.0
    resolution_minutes: PositiveInt = 5
    reverse_orders: bool = False
    trailing_stop: PositiveFloat = 99999.0
    take_profit: PositiveFloat = 30.0
    stop_loss: PositiveFloat = 10.0
    base_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 100


class _PineSignalEngine:
    """Reproduce the bar-close signal state used by the Pine v2 source.

    The source computes higher-timeframe Fibonacci series but never consumes
    them. This engine therefore evaluates only the daily series that affects
    orders. It returns entry calls and short lot keys to close.
    """

    def __init__(
        self,
        stdev_multiplier: float = 3.0,
        pivot_length: int = 14,
        fibonacci_percent: float = 0.0,
        reverse_orders: bool = False,
        trailing_stop: float = 99999.0,
        take_profit: float = 30.0,
        stop_loss: float = 10.0,
    ) -> None:
        self.stdev_multiplier = stdev_multiplier
        self.pivot_length = pivot_length
        self.fibonacci = fibonacci_percent / 100.0
        self.reverse_orders = reverse_orders
        self.trailing_stop = trailing_stop
        self.take_profit = take_profit
        self.stop_loss = stop_loss
        self.opens: deque[float] = deque(maxlen=18)
        self.highs: deque[float] = deque(maxlen=pivot_length)
        self.lows: deque[float] = deque(maxlen=pivot_length)
        self.highest_history: deque[float] = deque(maxlen=pivot_length)
        self.lowest_history: deque[float] = deque(maxlen=pivot_length)
        self.closes: deque[float] = deque(maxlen=3)
        self.fast_ema: float | None = None
        self.slow_ema: float | None = None
        self.signal_ema: float | None = None
        self.rsi_avg_gain: float | None = None
        self.rsi_avg_loss: float | None = None
        self.rsi_seed_gains: list[float] = []
        self.rsi_seed_losses: list[float] = []
        self.rsi_values: deque[float] = deque(maxlen=3)
        self.hpivot: float | None = None
        self.lpivot: float | None = None
        self.previous_fibs: list[float] | None = None
        self.active_side = 0
        self.stage = 0
        self.last_long_open: float | None = None
        self.last_short_open: float | None = None
        self.long_peak: float | None = None
        self.short_trough: float | None = None
        self.short_lot_opens: dict[str, float] = {}

    @staticmethod
    def _ema(previous: float | None, value: float, length: int) -> float:
        if previous is None:
            return value
        return previous + (2.0 / (length + 1.0)) * (value - previous)

    @staticmethod
    def _cross(previous_value: float, value: float, previous_level: float, level: float) -> bool:
        return (previous_value <= previous_level and value > level) or (
            previous_value >= previous_level and value < level
        )

    def _update_rsi(self, close: float) -> float | None:
        if not self.closes:
            return None
        change = close - self.closes[-1]
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.rsi_avg_gain is None or self.rsi_avg_loss is None:
            self.rsi_seed_gains.append(gain)
            self.rsi_seed_losses.append(loss)
            if len(self.rsi_seed_gains) < 45:
                return None
            self.rsi_avg_gain = sum(self.rsi_seed_gains) / 45
            self.rsi_avg_loss = sum(self.rsi_seed_losses) / 45
        else:
            self.rsi_avg_gain = (self.rsi_avg_gain * 44 + gain) / 45
            self.rsi_avg_loss = (self.rsi_avg_loss * 44 + loss) / 45
        if self.rsi_avg_loss == 0.0:
            return 100.0
        ratio = self.rsi_avg_gain / self.rsi_avg_loss
        return 100.0 - 100.0 / (1.0 + ratio)

    def _update_pivots(self, high: float, low: float) -> None:
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.pivot_length:
            return
        rolling_high = max(self.highs)
        rolling_low = min(self.lows)
        self.highest_history.append(rolling_high)
        self.lowest_history.append(rolling_low)
        if len(self.highest_history) == self.pivot_length and len(set(self.highest_history)) == 1:
            self.hpivot = rolling_high
        if len(self.lowest_history) == self.pivot_length and len(set(self.lowest_history)) == 1:
            self.lpivot = rolling_low

    def _fibs(self) -> list[float] | None:
        if self.hpivot is None or self.lpivot is None:
            return None
        span = self.hpivot - self.lpivot
        ratios = [self.fibonacci, 0.21, 0.30, 0.50, 0.62, 0.70, 1.0, 1.27, 2.0, -0.27, -1.0]
        return [self.lpivot + span * ratio for ratio in ratios]

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[list[_EntrySignal], list[str]]:
        """Consume one bar and return entry calls plus short lot keys to close."""
        prior_close = self.closes[-1] if self.closes else None
        rsi = self._update_rsi(close)
        self.fast_ema = self._ema(self.fast_ema, close, 12)
        self.slow_ema = self._ema(self.slow_ema, close, 26)
        macd = self.fast_ema - self.slow_ema
        self.signal_ema = self._ema(self.signal_ema, macd, 9)
        delta = macd - self.signal_ema

        self.opens.append(open_price)
        self._update_pivots(high, low)
        fibs = self._fibs()
        entries: list[_EntrySignal] = []
        closes: list[str] = []
        if rsi is not None:
            self.rsi_values.append(rsi)

        if (
            prior_close is not None
            and fibs is not None
            and self.previous_fibs is not None
            and len(self.rsi_values) == 3
        ):
            rsi_up = self.rsi_values[2] > self.rsi_values[1] > self.rsi_values[0]
            rsi_down = self.rsi_values[2] < self.rsi_values[1] < self.rsi_values[0]
            long_gate = delta > 0.0 and rsi < 90.0 and rsi_up
            short_gate = delta < 0.0 and rsi > 10.0 and rsi_down
            raw_long = self._cross(prior_close, close, self.previous_fibs[0], fibs[0]) and long_gate
            raw_short = self._cross(prior_close, close, self.previous_fibs[6], fibs[6]) and short_gate
            if self.reverse_orders:
                raw_long, raw_short = raw_short, raw_long

            new_side = 1 if raw_long else -1 if raw_short else 0
            if new_side and new_side != self.active_side:
                self.active_side = new_side
                self.stage = 0
                key = "Long" if new_side > 0 else "Short"
                entries.append(_EntrySignal(new_side, 1, key))
                if new_side > 0:
                    self.short_lot_opens.clear()
                    self.last_long_open = open_price
                    self.long_peak = high
                else:
                    self.last_short_open = open_price
                    self.short_trough = low
                    self.short_lot_opens[key] = open_price
            elif self.active_side != 0:
                gate = long_gate if self.active_side > 0 else short_gate
                levels = [1, 2, 3] if self.active_side > 0 else [5, 4, 3]
                if self.stage < 3 and gate and self._cross(
                    prior_close,
                    close,
                    self.previous_fibs[levels[self.stage]],
                    fibs[levels[self.stage]],
                ):
                    self.stage += 1
                    multiplier = [2, 4, 8][self.stage - 1]
                    key = f"Long{self.stage}" if self.active_side > 0 else f"Short{self.stage}"
                    entries.append(_EntrySignal(self.active_side, multiplier, key))
                    if self.active_side < 0:
                        self.short_lot_opens[key] = open_price
                elif self.stage >= 1 and ((self.active_side > 0 and raw_long) or (self.active_side < 0 and raw_short)):
                    self.stage = min(self.stage + 1, 9)
                    multiplier = [5, 6, 7, 8, 9, 10][self.stage - 4] if self.stage >= 4 else 5
                    key = "Long" if self.active_side > 0 else "Short"
                    entries.append(_EntrySignal(self.active_side, multiplier, key))
                    if self.active_side < 0:
                        self.last_short_open = open_price
                        self.short_lot_opens[key] = open_price

        if self.active_side > 0:
            self.long_peak = high if self.long_peak is None else max(self.long_peak, high)
        elif self.active_side < 0:
            self.short_trough = low if self.short_trough is None else min(self.short_trough, low)
            for key, entry_open in tuple(self.short_lot_opens.items()):
                if low <= entry_open - self.take_profit or high >= entry_open + self.stop_loss:
                    closes.append(key)
                    del self.short_lot_opens[key]

        self.previous_fibs = fibs
        self.closes.append(close)
        return entries, closes

    def reset(self) -> None:
        """Restore the initial state without changing configured inputs."""
        self.__init__(
            stdev_multiplier=self.stdev_multiplier,
            pivot_length=self.pivot_length,
            fibonacci_percent=self.fibonacci * 100.0,
            reverse_orders=self.reverse_orders,
            trailing_stop=self.trailing_stop,
            take_profit=self.take_profit,
            stop_loss=self.stop_loss,
        )


class IncrementalOrderSizeFibonacciRetracementTrendFollowing(Strategy):
    """Submit the FMZ strategy's incremental market entries on daily bars."""

    def __init__(
        self,
        config: IncrementalOrderSizeFibonacciRetracementTrendFollowingConfig,
    ) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal = _PineSignalEngine(
            stdev_multiplier=config.stdev_multiplier,
            pivot_length=config.pivot_length,
            fibonacci_percent=config.fibonacci_percent,
            reverse_orders=config.reverse_orders,
            trailing_stop=config.trailing_stop,
            take_profit=config.take_profit,
            stop_loss=config.stop_loss,
        )
        self.lot_quantities: dict[str, float] = {}
        self.pending_entry: _EntrySignal | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data, submit=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._update_signal(bar, submit=True)

    def _update_signal(self, bar: Bar, submit: bool) -> None:
        entries, close_keys = self.signal.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not submit or self._has_active_orders():
            return
        for key in close_keys:
            self._close_short_lot(key)
        for entry in entries:
            self._submit_entry(entry)

    def _has_active_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, multiplier: float):
        assert self.instrument is not None
        return self.instrument.make_qty(self.config.base_quantity * multiplier)

    def _submit_entry(self, entry: _EntrySignal) -> None:
        is_opposite = (entry.side > 0 and self.portfolio.is_net_short(self.config.instrument_id)) or (
            entry.side < 0 and self.portfolio.is_net_long(self.config.instrument_id)
        )
        if is_opposite:
            self.pending_entry = entry
            self.lot_quantities.clear()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        quantity = self._quantity(entry.multiplier)
        side = OrderSide.BUY if entry.side > 0 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        if entry.side < 0:
            self.lot_quantities[entry.lot_key] = self.lot_quantities.get(entry.lot_key, 0.0) + float(quantity)

    def on_position_closed(self, event) -> None:
        """Complete Pine-style reversal after the prior net position closes."""
        if event.instrument_id != self.config.instrument_id or self.pending_entry is None:
            return
        entry = self.pending_entry
        self.pending_entry = None
        self._submit_entry(entry)

    def _close_short_lot(self, key: str) -> None:
        multiplier = self.lot_quantities.pop(key, 0.0)
        if multiplier <= 0.0 or not self.portfolio.is_net_short(self.config.instrument_id):
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=self._quantity(multiplier / self.config.base_quantity),
            reduce_only=True,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self.lot_quantities.clear()
        self.pending_entry = None
