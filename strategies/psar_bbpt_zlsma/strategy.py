from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled, PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "psar-bbpt-zlsma"

class _ParabolicSar:
    """Parabolic SAR using Pine's start, increment, and maximum inputs."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start

        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        elif sar < high:
            self._below = True
            sar = self._extreme
            self._extreme = high
            self._acceleration = self._start
        else:
            if low < self._extreme:
                self._extreme = low
                self._acceleration = min(self._acceleration + self._increment, self._maximum)
            sar = max(sar, *self._highs)
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


def _linear_regression(values: deque[float], offset: int) -> float | None:
    """Return Pine's linear-regression value at the requested offset."""

    count = len(values)
    if count != values.maxlen:
        return None
    mean_x = (count - 1) / 2.0
    mean_y = sum(values) / count
    denominator = sum((index - mean_x) ** 2 for index in range(count))
    slope = sum((index - mean_x) * (value - mean_y) for index, value in enumerate(values)) / denominator
    intercept = mean_y - slope * mean_x
    return intercept + slope * (count - 1 - offset)


class _ZeroLagLeastSquares:
    """Double linear-regression moving average used by the source strategy."""

    def __init__(self, period: int, offset: int) -> None:
        self._period = period
        self._offset = offset
        self._source: deque[float] = deque(maxlen=period)
        self._first_pass: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._source.append(value)
        first = _linear_regression(self._source, self._offset)
        if first is None:
            return None
        self._first_pass.append(first)
        second = _linear_regression(self._first_pass, self._offset)
        if second is None:
            return None
        self.value = first + (first - second)
        return self.value

    def reset(self) -> None:
        self._source.clear()
        self._first_pass.clear()
        self.value = None


class _AverageTrueRange:
    """Pine-compatible Wilder average true range."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
        else:
            self.value = ((self._period - 1) * self.value + true_range) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self._previous_close = None
        self.value = None


class _ExponentialMovingAverage:
    """Pine-compatible EMA seeded with the first observed value."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


def _bbpt_histograms(
    close: float,
    lowest: float,
    highest: float,
    atr: float,
) -> tuple[float, float]:
    """Return the source's bull and bear histogram values."""

    if atr <= 0.0:
        return 0.0, 0.0
    bull_trend = (close - lowest) / atr
    bear_trend = (highest - close) / atr
    bull_histogram = bull_trend - 2.0 if bull_trend < 2.0 else 0.0
    bear_histogram = 2.0 - bear_trend if bear_trend < 2.0 else 0.0
    return bull_histogram, bear_histogram


def _entry_signal(
    *,
    previous_direction: int,
    direction: int,
    open_price: float,
    high: float,
    low: float,
    close: float,
    zlsma: float,
    previous_zlsma: float,
    bull_histogram: float,
    bear_histogram: float,
    switch_bbpt: bool,
    angle_filter: bool,
    ema_filter: bool,
    ema: float | None,
    in_session: bool,
    max_stop_percent: float,
    stop_offset_percent: float,
) -> tuple[OrderSide, float] | None:
    """Return the source entry side and its percentage stop distance."""

    stop_percent = abs(close - zlsma) / close * 100.0 + stop_offset_percent
    if stop_percent > max_stop_percent or not in_session:
        return None
    zlsma_long = min(open_price, high, low, close) > zlsma
    zlsma_short = max(open_price, high, low, close) < zlsma
    slope = zlsma - previous_zlsma
    angle_long = not angle_filter or slope > 1.0
    angle_short = not angle_filter or slope < -1.0
    ema_long = not ema_filter or (ema is not None and close > ema)
    ema_short = not ema_filter or (ema is not None and close < ema)
    bbpt_long = bull_histogram if switch_bbpt else bear_histogram
    bbpt_short = bear_histogram if switch_bbpt else bull_histogram
    if previous_direction == -1 and direction == 1 and zlsma_long and bbpt_long != 0.0 and angle_long and ema_long:
        return OrderSide.BUY, stop_percent
    if previous_direction == 1 and direction == -1 and zlsma_short and bbpt_short != 0.0 and angle_short and ema_short:
        return OrderSide.SELL, stop_percent
    return None


class PsarBbptZlsmaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.05
    sar_increment: PositiveFloat = 0.05
    sar_maximum: PositiveFloat = 0.13
    zlsma_length: PositiveInt = 50
    zlsma_offset: int = 0
    switch_bbpt: bool = False
    enable_sessions: bool = False
    london_session: bool = False
    new_york_session: bool = False
    tokyo_session: bool = False
    sydney_session: bool = False
    zlsma_angle_filter: bool = True
    ema_filter: bool = False
    ema_length: PositiveInt = 50
    max_stop_percent: PositiveFloat = 0.2
    stop_offset_percent: float = 0.02
    take_profit_1_multiplier: PositiveFloat = 1.0
    take_profit_2_multiplier: PositiveFloat = 2.0
    take_profit_1_close_percent: PositiveFloat = 0.001
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186057
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class PsarBbptZlsmaStrategy(Strategy):
    """Trade PSAR reversals confirmed by ZLSMA, BBPT, sessions, and EMA.

    Stops use the signal bar's ZLSMA distance. Profit targets use the filled
    entry price, and the remaining stop moves to breakeven after target one.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1 ETH order maps to ``order_fraction``).
    Resting stop and target orders are reduce-only. An open position without a live
    reduce-only stop (for example after a restart) cancels open orders and closes
    reduce-only through a persistent latch until flat with nothing pending; shutdown
    cancels orders and closes reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, unprotected-position latch
    and shutdown close.
    """

    _NEW_YORK = ZoneInfo("America/New_York")

    def __init__(self, config: PsarBbptZlsmaStrategyConfig) -> None:
        super().__init__(config)
        if config.sar_start > config.sar_maximum:
            raise ValueError("sar_start must not exceed sar_maximum")
        if config.zlsma_offset < 0 or config.zlsma_offset >= config.zlsma_length:
            raise ValueError("zlsma_offset must be in the range [0, zlsma_length)")
        if config.stop_offset_percent < 0.0:
            raise ValueError("stop_offset_percent must not be negative")
        if config.take_profit_1_close_percent > 100.0:
            raise ValueError("take_profit_1_close_percent must not exceed 100")
        if config.max_stop_percent < 0.001:
            raise ValueError("max_stop_percent must be at least 0.001")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _ParabolicSar(float(config.sar_start), float(config.sar_increment), float(config.sar_maximum))
        self._zlsma = _ZeroLagLeastSquares(int(config.zlsma_length), int(config.zlsma_offset))
        self._atr = _AverageTrueRange(5)
        self._ema = _ExponentialMovingAverage(int(config.ema_length))
        self._highs: deque[float] = deque(maxlen=50)
        self._lows: deque[float] = deque(maxlen=50)
        self._previous_direction: int | None = None
        self._previous_zlsma: float | None = None
        self._pending_risk: tuple[OrderSide, float, float] | None = None
        self._exit_orders: dict[object, str] = {}
        self._entry_average: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, allow_entry=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._advance(bar, allow_entry=self._protect())

    def _protect(self) -> bool:
        """Latch-close any position without a live reduce-only stop; True when entries may run."""
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if in_position and not self._exit_pending and not self._has_live_stop():
            self._exit_pending = True
        if not self._exit_pending:
            return True
        return not self._latch_exit(in_position)

    def _has_live_stop(self) -> bool:
        for client_order_id, label in self._exit_orders.items():
            if not label.startswith("stop_"):
                continue
            order = self.cache.order(client_order_id)
            if order is not None and not order.is_closed:
                return True
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_risk = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._exit_orders.clear()
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _advance(self, bar: Bar, *, allow_entry: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        sar = self._sar.update(high, low, close)
        zlsma = self._zlsma.update(close)
        atr = self._atr.update(high, low, close)
        ema = self._ema.update(close)
        self._highs.append(high)
        self._lows.append(low)
        direction = None if sar is None else (1 if sar < close else -1)
        previous_direction = self._previous_direction
        previous_zlsma = self._previous_zlsma
        if direction is not None:
            self._previous_direction = direction
        if zlsma is not None:
            self._previous_zlsma = zlsma
        if (
            not allow_entry
            or direction is None
            or previous_direction is None
            or zlsma is None
            or previous_zlsma is None
            or atr is None
            or len(self._highs) < 50
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_entry_order()
        ):
            return
        bull_histogram, bear_histogram = _bbpt_histograms(close, min(self._lows), max(self._highs), atr)
        signal = _entry_signal(
            previous_direction=previous_direction,
            direction=direction,
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            zlsma=zlsma,
            previous_zlsma=previous_zlsma,
            bull_histogram=bull_histogram,
            bear_histogram=bear_histogram,
            switch_bbpt=bool(self.config.switch_bbpt),
            angle_filter=bool(self.config.zlsma_angle_filter),
            ema_filter=bool(self.config.ema_filter),
            ema=ema,
            in_session=self._in_session(bar.ts_event),
            max_stop_percent=float(self.config.max_stop_percent),
            stop_offset_percent=float(self.config.stop_offset_percent),
        )
        if signal is None:
            return
        side, stop_percent = signal
        self._submit_entry(side, stop_percent, close)

    def _submit_entry(self, side: OrderSide, stop_percent: float, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self._pending_risk = (side, stop_percent, close)
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def _has_entry_order(self) -> bool:
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        orders += self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return any(order.client_order_id not in self._exit_orders for order in orders)

    def _in_session(self, timestamp_ns: int) -> bool:
        if not self.config.enable_sessions:
            return True
        local_time = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=self._NEW_YORK)
        minute = local_time.hour * 60 + local_time.minute
        selected = []
        if self.config.london_session:
            selected.append((180, 720))
        if self.config.new_york_session:
            selected.append((480, 1020))
        if self.config.tokyo_session:
            selected.append((1200, 240))
        if self.config.sydney_session:
            selected.append((1020, 120))
        return any(start <= minute < end if start < end else minute >= start or minute < end for start, end in selected)

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id != self.config.instrument_id or self._pending_risk is None or self.instrument is None:
            return
        side, stop_percent, signal_close = self._pending_risk
        self._pending_risk = None
        self._entry_average = float(event.avg_px_open)
        exit_side = OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY
        stop_factor = 1.0 - stop_percent / 100.0 if side == OrderSide.BUY else 1.0 + stop_percent / 100.0
        stop_price = signal_close * stop_factor
        target_sign = 1.0 if side == OrderSide.BUY else -1.0
        target_1 = self._entry_average * (1.0 + target_sign * stop_percent * float(self.config.take_profit_1_multiplier) / 100.0)
        target_2 = self._entry_average * (1.0 + target_sign * stop_percent * float(self.config.take_profit_2_multiplier) / 100.0)
        total = event.quantity.as_double()
        first_raw = total * float(self.config.take_profit_1_close_percent) / 100.0
        try:
            first_quantity = self.instrument.make_qty(first_raw)
        except ValueError:
            first_quantity = None
        first = 0.0 if first_quantity is None else first_quantity.as_double()
        if first > 0.0 and first < total:
            self._submit_exit_pair(exit_side, first_quantity, stop_price, target_1, "one")
        remaining = total - first
        if remaining > 0.0:
            self._submit_exit_pair(exit_side, self.instrument.make_qty(remaining), stop_price, target_2, "two")

    def _submit_exit_pair(self, side: OrderSide, quantity, stop_price: float, target_price: float, tranche: str) -> None:
        assert self.instrument is not None
        stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        target = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=self.instrument.make_price(target_price),
            reduce_only=True,
        )
        self._exit_orders[stop.client_order_id] = f"stop_{tranche}"
        self._exit_orders[target.client_order_id] = f"target_{tranche}"
        self.submit_order(stop)
        self.submit_order(target)

    def on_order_filled(self, event: OrderFilled) -> None:
        label = self._exit_orders.get(event.client_order_id)
        if label is None:
            return
        tranche = label.rsplit("_", 1)[1]
        sibling = f"target_{tranche}" if label.startswith("stop_") else f"stop_{tranche}"
        self._cancel_exit(sibling)
        if label == "target_one":
            self._move_second_stop_to_breakeven()

    def _cancel_exit(self, label: str) -> None:
        for client_order_id, stored_label in list(self._exit_orders.items()):
            if stored_label != label:
                continue
            order = self.cache.order(client_order_id)
            if order is not None and order.is_open:
                self.cancel_order(order)

    def _move_second_stop_to_breakeven(self) -> None:
        if self.instrument is None or self._entry_average is None:
            return
        for client_order_id, label in list(self._exit_orders.items()):
            if label != "stop_two":
                continue
            order = self.cache.order(client_order_id)
            if order is None or not order.is_open:
                return
            quantity = order.quantity
            side = order.side
            self.cancel_order(order)
            replacement = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(self._entry_average),
                reduce_only=True,
            )
            self._exit_orders[replacement.client_order_id] = "stop_two"
            self.submit_order(replacement)
            return

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        for client_order_id in list(self._exit_orders):
            order = self.cache.order(client_order_id)
            if order is not None and order.is_open:
                self.cancel_order(order)
        self._exit_orders.clear()
        self._entry_average = None

    def on_stop(self) -> None:
        self._pending_risk = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sar.reset()
        self._zlsma.reset()
        self._atr.reset()
        self._ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._previous_direction = None
        self._previous_zlsma = None
        self._pending_risk = None
        self._exit_orders.clear()
        self._entry_average = None
        self._exit_pending = False
