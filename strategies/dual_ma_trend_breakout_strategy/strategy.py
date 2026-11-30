from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-trend-breakout-strategy"


class _WilderRma:
    """Maintain Pine-compatible Wilder smoothing with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._seed: list[float] = []
        self.initialized = False

    def update(self, value: float) -> float | None:
        if not self.initialized:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            self.initialized = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._seed.clear()
        self.initialized = False


@dataclass(frozen=True)
class _Signals:
    """Return the source entry conditions and their directional channel signals."""

    long_entry: bool
    short_entry: bool
    up: bool
    down: bool


class DualMaTrendBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enable_long: bool = True
    enable_short: bool = True
    use_stops: bool = False
    stop_percent: PositiveFloat = 5.0
    use_ohlc4: bool = False
    use_fast_filter: bool = True
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 21
    bars_quantity: int = 2
    use_extreme: bool = True
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMaTrendBreakoutStrategy(Strategy):
    """Port FMZ 438058 without changing its bar-close signal direction.

    The Pine source uses midpoint price channels named as moving averages. Its
    trend is sticky, while entries combine reversal candle runs, a channel
    extreme, and an optional crypto-bottom condition. Stops are updated only by
    the regular directional signal, matching the source recursive stop series.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The optional source stop (``use_stops``) is kept; the added
    ``stop_loss_pct`` loss exit (not in the source) is always active and closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price. Both stops latch (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMaTrendBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if not 0 <= config.bars_quantity <= 3:
            raise ValueError("bars_quantity must be between 0 and 3")
        if config.stop_percent > 50.0:
            raise ValueError("stop_percent must be <= 50")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._source_window = max(int(config.slow_length), int(config.fast_length))
        self._sources: deque[float] = deque(maxlen=self._source_window)
        self._closes_for_mac: deque[float] = deque(maxlen=10)
        self._deviations: deque[float] = deque(maxlen=100)
        self._bar_directions: deque[int] = deque(maxlen=3)
        self._fast_up = _WilderRma(2)
        self._fast_down = _WilderRma(2)
        self._trend: int | None = None
        self._previous_center: float | None = None
        self._previous_close: float | None = None
        self._previous_body_low: float | None = None
        self._previous_low: float | None = None
        self._previous_high: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and (
            self._stop_hit(high=high, low=low, is_long=is_long, is_short=is_short)
            or self._loss_hit(high, low, is_long=is_long)
        ):
            self._exit_pending = True

        signals = self._advance(bar)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals.long_entry and self.config.enable_long and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif signals.short_entry and self.config.enable_short and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> _Signals | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = (open_price + high + low + close) / 4.0 if self.config.use_ohlc4 else close
        previous_close = self._previous_close
        previous_body_low = self._previous_body_low

        self._sources.append(source)
        self._closes_for_mac.append(close)
        direction = 1 if close > open_price else -1 if close < open_price else 0
        self._bar_directions.append(direction)

        fast_rsi: float | None = None
        if previous_close is not None:
            change = close - previous_close
            fast_up = self._fast_up.update(max(change, 0.0))
            fast_down = self._fast_down.update(max(-change, 0.0))
            if fast_up is not None and fast_down is not None:
                if fast_down == 0.0:
                    fast_rsi = 100.0
                elif fast_up == 0.0:
                    fast_rsi = 0.0
                else:
                    fast_rsi = 100.0 - 100.0 / (1.0 + fast_up / fast_down)

        crypto_bottom = False
        if len(self._closes_for_mac) == 10:
            mac = sum(self._closes_for_mac) / 10.0
            deviation = abs(close - mac)
            self._deviations.append(deviation)
            if len(self._deviations) == 100 and fast_rsi is not None and previous_body_low is not None:
                mean_deviation = sum(self._deviations) / 100.0
                body_low = min(open_price, close)
                crypto_bottom = (
                    close < open_price
                    and deviation > mean_deviation * 3.0
                    and body_low < previous_body_low
                    and fast_rsi < 10.0
                )

        self._previous_close = close
        self._previous_body_low = min(open_price, close)
        if len(self._sources) < self._source_window:
            return None

        sources = list(self._sources)
        slow_sources = sources[-int(self.config.slow_length) :]
        center = (max(slow_sources) + min(slow_sources)) / 2.0
        fast_sources = sources[-int(self.config.fast_length) :]
        center_fast = (max(fast_sources) + min(fast_sources)) / 2.0

        if self._previous_center is not None:
            if self._previous_low is not None and low > center and self._previous_low > self._previous_center:
                self._trend = 1
            elif self._previous_high is not None and high < center and self._previous_high < self._previous_center:
                self._trend = -1

        self._previous_center = center
        self._previous_low = low
        self._previous_high = high

        red_bars = self._candle_run(-1)
        green_bars = self._candle_run(1)
        up = self._trend == 1 and (low < center_fast or not self.config.use_fast_filter) and red_bars
        down = self._trend == -1 and (high > center_fast or not self.config.use_fast_filter) and green_bars
        extreme_long = high < center and high < center_fast and direction == -1

        if self.config.use_stops:
            if up:
                self._long_stop = close * (1.0 - float(self.config.stop_percent) / 100.0)
            if down:
                self._short_stop = close * (1.0 + float(self.config.stop_percent) / 100.0)

        return _Signals(
            long_entry=up or (extreme_long and self.config.use_extreme) or crypto_bottom,
            short_entry=down,
            up=up,
            down=down,
        )

    def _candle_run(self, direction: int) -> bool:
        count = int(self.config.bars_quantity)
        if count == 0:
            return True
        if len(self._bar_directions) < count:
            return False
        return all(value == direction for value in list(self._bar_directions)[-count:])

    def _stop_hit(self, *, high: float, low: float, is_long: bool, is_short: bool) -> bool:
        if not self.config.use_stops:
            return False
        if is_long and self._long_stop is not None:
            return low <= self._long_stop
        if is_short and self._short_stop is not None:
            return high >= self._short_stop
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sources.clear()
        self._closes_for_mac.clear()
        self._deviations.clear()
        self._bar_directions.clear()
        self._fast_up.reset()
        self._fast_down.reset()
        self._trend = None
        self._previous_center = None
        self._previous_close = None
        self._previous_body_low = None
        self._long_stop = None
        self._short_stop = None
        self._previous_low = None
        self._previous_high = None
        self._exit_pending = False
        self._deferred_entry = None
