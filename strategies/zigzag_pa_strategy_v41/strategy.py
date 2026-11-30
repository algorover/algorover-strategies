from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import nan

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _ratio(numerator: float, denominator: float) -> float:
    """Return a Pine-compatible invalid value when a price leg is flat."""
    return numerator / denominator if denominator != 0.0 else nan


def pattern_ratios(
    x: float,
    a: float,
    b: float,
    c: float,
    d: float,
) -> tuple[float, float, float, float]:
    """Return the XAB, XAD, ABC, and BCD absolute leg ratios."""
    return (
        _ratio(abs(b - a), abs(x - a)),
        _ratio(abs(a - d), abs(x - a)),
        _ratio(abs(b - c), abs(a - b)),
        _ratio(abs(c - d), abs(b - c)),
    )


def _side_matches(mode: int, condition: bool, d: float, c: float) -> bool:
    return condition and (d < c if mode == 1 else d > c)


def matches_pattern(mode: int, x: float, a: float, b: float, c: float, d: float) -> bool:
    """Return whether the five pivots match any FMZ entry pattern for the mode."""
    xab, xad, abc, bcd = pattern_ratios(x, a, b, c, d)
    patterns = (
        0.382 <= abc <= 0.886 and 1.13 <= bcd <= 2.618,  # AB=CD
        0.382 <= xab <= 0.5
        and 0.382 <= abc <= 0.886
        and 1.618 <= bcd <= 2.618
        and xad <= 0.618
        and xad <= 1.0,  # Bat
        xab <= 0.382 and 0.382 <= abc <= 0.886 and 2.0 <= bcd <= 3.618 and xad <= 1.13,  # Alt Bat
        xab <= 0.786
        and 0.382 <= abc <= 0.886
        and 1.618 <= bcd <= 2.618
        and 1.27 <= xad <= 1.618,  # Butterfly
        0.5 <= xab <= 0.618
        and 0.382 <= abc <= 0.886
        and 1.13 <= bcd <= 2.618
        and 0.75 <= xad <= 0.875,  # Gartley
        0.5 <= xab <= 0.875
        and 0.382 <= abc <= 0.886
        and 2.0 <= bcd <= 5.0
        and 1.382 <= xad <= 5.0,  # Crab
        0.5 <= xab <= 0.875
        and 1.13 <= abc <= 1.618
        and 1.27 <= bcd <= 2.24
        and 0.886 <= xad <= 1.13,  # Shark
        1.13 <= xab <= 1.618
        and 1.618 <= abc <= 2.24
        and 0.5 <= bcd <= 0.625
        and 0.0 <= xad <= 0.236,  # 5-O
        1.27 <= xab <= 1.618 and 0.0 <= abc <= 5.0 and 1.27 <= bcd <= 1.618 and 0.0 <= xad <= 5.0,
        2.0 <= xab <= 10.0
        and 0.9 <= abc <= 1.1
        and 0.236 <= bcd <= 0.88
        and 0.9 <= xad <= 1.1,  # Head and shoulders
        0.382 <= xab <= 0.618
        and 0.382 <= abc <= 0.618
        and 0.382 <= bcd <= 0.618
        and 0.236 <= xad <= 0.764,  # Contracting triangle
        1.236 <= xab <= 1.618
        and 1.0 <= abc <= 1.618
        and 1.236 <= bcd <= 2.0
        and 2.0 <= xad <= 2.236,  # Expanding triangle
        0.5 <= xab <= 0.886
        and 1.0 <= abc <= 2.618
        and 1.618 <= bcd <= 2.618
        and 0.886 <= xad <= 1.0,  # Anti Bat
        0.236 <= xab <= 0.886
        and 1.13 <= abc <= 2.618
        and 1.0 <= bcd <= 1.382
        and 0.5 <= xad <= 0.886,  # Anti Butterfly
        0.5 <= xab <= 0.886
        and 1.0 <= abc <= 2.618
        and 1.5 <= bcd <= 5.0
        and 1.0 <= xad <= 5.0,  # Anti Gartley
        0.25 <= xab <= 0.5
        and 1.13 <= abc <= 2.618
        and 1.618 <= bcd <= 2.618
        and 0.5 <= xad <= 0.75,  # Anti Crab
        0.382 <= xab <= 0.875
        and 0.5 <= abc <= 1.0
        and 1.25 <= bcd <= 2.618
        and 0.5 <= xad <= 1.25,  # Anti Shark
    )
    return _side_matches(mode, any(patterns), d, c)


def fib_level(d: float, c: float, rate: float) -> float:
    """Return the source Fibonacci level projected from the latest CD leg."""
    distance = abs(d - c)
    return d - distance * rate if d > c else d + distance * rate


class ZigzagPaStrategyV41Config(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    target1_trade_size: PositiveFloat = 10000.0
    target1_entry_rate: float = 0.236
    target1_take_profit_rate: float = 0.618
    target1_stop_loss_rate: float = -0.236
    target2_active: bool = False
    target2_trade_size: PositiveFloat = 10000.0
    target2_entry_rate: float = 0.236
    target2_take_profit_rate: float = 1.618
    target2_stop_loss_rate: float = -0.236
    warmup_days: PositiveInt = 20


class ZigzagPaStrategyV41(Strategy):
    """Trade FMZ harmonic ZigZag signals with CD-leg Fibonacci exits.

    The source uses ordinary candles and a 60-minute alternate timeframe by
    default. The configured one-hour bar stream is therefore the signal stream.
    The source declares zero pyramiding, so only the first eligible target owns
    the net position; target two can enter only when target one is not eligible.
    """

    def __init__(self, config: ZigzagPaStrategyV41Config) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._direction = 0
        self._previous_up: bool | None = None
        self._previous_down: bool | None = None
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._pivots: deque[float] = deque(maxlen=5)
        self._active_target: int | None = None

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
            self._update_pivots(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._update_pivots(bar)
        if self._has_pending() or len(self._pivots) < 5:
            return

        d, c, b, a, x = list(self._pivots)
        if abs(d - c) == 0.0:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            target = self._active_target or 1
            take_profit_rate, stop_loss_rate = self._exit_rates(target)
            take_profit = fib_level(d, c, take_profit_rate)
            stop_loss = fib_level(d, c, stop_loss_rate)
            should_close = (is_long and (high >= take_profit or low <= stop_loss)) or (
                is_short and (low <= take_profit or high >= stop_loss)
            )
            if should_close:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._active_target = None
                is_long = False
                is_short = False

        bull = matches_pattern(1, x, a, b, c, d)
        bear = matches_pattern(-1, x, a, b, c, d)
        for target in (1, 2):
            if target == 2 and not self.config.target2_active:
                continue
            entry_rate, trade_size = self._entry_settings(target)
            entry = fib_level(d, c, entry_rate)
            if bull and close <= entry and not is_long:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._enter(OrderSide.BUY, trade_size)
                self._active_target = target
                return
            if bear and close >= entry and not is_short:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._enter(OrderSide.SELL, trade_size)
                self._active_target = target
                return

    def _update_pivots(self, bar: Bar) -> bool:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        is_up = close >= open_
        is_down = close <= open_
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        added = False

        if self._previous_up is not None and self._previous_down is not None:
            previous_direction = self._direction
            if self._previous_up and is_down:
                self._direction = -1
            elif self._previous_down and is_up:
                self._direction = 1
            if self._previous_up and is_down and previous_direction != -1:
                self._pivots.appendleft(max(self._highs))
                added = True
            elif self._previous_down and is_up and previous_direction != 1:
                self._pivots.appendleft(min(self._lows))
                added = True

        self._previous_up = is_up
        self._previous_down = is_down
        return added

    def _entry_settings(self, target: int) -> tuple[float, float]:
        """Return the entry rate and raw trade size for a target number."""
        if target == 2:
            return float(self.config.target2_entry_rate), float(self.config.target2_trade_size)
        return float(self.config.target1_entry_rate), float(self.config.target1_trade_size)

    def _exit_rates(self, target: int) -> tuple[float, float]:
        """Return the take-profit and stop-loss rates for a target number."""
        if target == 2:
            return float(self.config.target2_take_profit_rate), float(self.config.target2_stop_loss_rate)
        return float(self.config.target1_take_profit_rate), float(self.config.target1_stop_loss_rate)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, raw_size: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_size, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._direction = 0
        self._previous_up = None
        self._previous_down = None
        self._highs.clear()
        self._lows.clear()
        self._pivots.clear()
        self._active_target = None
