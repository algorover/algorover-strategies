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


STRATEGY_SLUG = "dual-moving-average-trend-tracking"


class DualMovingAverageTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = True
    use_stops: bool = False
    stop_percent: PositiveFloat = 5.0
    use_ohlc4: bool = False
    use_fast_filter: bool = True
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 21
    candle_count: int = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


@dataclass(frozen=True)
class _Signal:
    long: bool
    short: bool


class _TrendSignalState:
    """Reproduce the recursive Pine channel and candle-filter state."""

    def __init__(self, *, fast_length: int, slow_length: int, candle_count: int) -> None:
        self._fast_sources: deque[float] = deque(maxlen=fast_length)
        self._slow_sources: deque[float] = deque(maxlen=slow_length)
        self._candles: deque[int] = deque(maxlen=max(candle_count, 1))
        self._previous_center: float | None = None
        self._previous_center2: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._trend1: int | None = None
        self._trend: int | None = None
        self._candle_count = candle_count

    def update(
        self,
        *,
        source: float,
        open_price: float,
        high: float,
        low: float,
        close: float,
        use_fast_filter: bool,
    ) -> _Signal:
        self._fast_sources.append(source)
        self._slow_sources.append(source)
        center = (max(self._slow_sources) + min(self._slow_sources)) / 2.0
        center2 = (max(self._fast_sources) + min(self._fast_sources)) / 2.0

        previous_trend1 = self._trend1
        if (
            self._previous_center is not None
            and self._previous_low is not None
            and low > center
            and self._previous_low > self._previous_center
        ):
            trend1 = 1
        elif (
            self._previous_center is not None
            and self._previous_high is not None
            and high < center
            and self._previous_high < self._previous_center
        ):
            trend1 = -1
        else:
            trend1 = previous_trend1

        if (
            self._previous_center2 is not None
            and self._previous_low is not None
            and low > center2
            and self._previous_low > self._previous_center2
        ):
            trend2 = 1
        elif (
            self._previous_center2 is not None
            and self._previous_high is not None
            and high < center2
            and self._previous_high < self._previous_center2
        ):
            trend2 = -1
        else:
            # The source intentionally falls back to the prior slow-channel trend.
            trend2 = previous_trend1

        if trend1 == 1 and trend2 == 1:
            self._trend = 1
        elif trend2 == -1:
            # The duplicated Pine comparison reduces to this single condition.
            self._trend = -1

        candle = 1 if close > open_price else -1 if close < open_price else 0
        self._candles.append(candle)
        red_bars = self._matching_candles(-1)
        green_bars = self._matching_candles(1)
        signal = _Signal(
            long=self._trend == 1 and (low < center2 or not use_fast_filter) and red_bars,
            short=self._trend == -1 and (high > center2 or not use_fast_filter) and green_bars,
        )

        self._trend1 = trend1
        self._previous_center = center
        self._previous_center2 = center2
        self._previous_high = high
        self._previous_low = low
        return signal

    def _matching_candles(self, direction: int) -> bool:
        if self._candle_count == 0:
            return True
        return len(self._candles) >= self._candle_count and all(
            candle == direction for candle in self._candles
        )

    def reset(self) -> None:
        self._fast_sources.clear()
        self._slow_sources.clear()
        self._candles.clear()
        self._previous_center = None
        self._previous_center2 = None
        self._previous_high = None
        self._previous_low = None
        self._trend1 = None
        self._trend = None


class DualMovingAverageTrendTracking(Strategy):
    """Channel-trend pullbacks with optional fixed-percentage protective stops.

    This is a bar-based port of FMZ strategy 439837. The source labels the
    method as moving-average tracking, but its executable signals use the
    midpoints of fast and slow rolling price channels. The plotted five-period
    EMA does not participate in trading decisions and is therefore omitted.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added always-on ``stop_loss_pct`` loss exit (not in the
    source) and the optional source ``use_stops`` stop both close reduce-only and latch
    (cancel open orders, keep closing) until flat with nothing pending; no entry is
    taken on that bar.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMovingAverageTrendTrackingConfig) -> None:
        super().__init__(config)
        if not 0 <= config.candle_count <= 3:
            raise ValueError("candle_count must be between 0 and 3")
        if config.stop_percent > 50.0:
            raise ValueError("stop_percent must be <= 50")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _TrendSignalState(
            fast_length=int(config.fast_length),
            slow_length=int(config.slow_length),
            candle_count=config.candle_count,
        )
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and (
            self._stop_hit(high=high, low=low, is_long=is_long, is_short=is_short)
            or self._loss_stop_hit(high=high, low=low, is_long=is_long)
        )

        signal = self._advance(bar)
        close = bar.close.as_double()
        if self.config.use_stops:
            stop_fraction = float(self.config.stop_percent) / 100.0
            if signal.long:
                self._long_stop = close * (1.0 - stop_fraction)
            if signal.short:
                self._short_stop = close * (1.0 + stop_fraction)

        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if signal.long and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif signal.short and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._close_all()
        self._deferred_entry = (side, price)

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
        self._long_stop = None
        self._short_stop = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _loss_stop_hit(self, *, high: float, low: float, is_long: bool) -> bool:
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

    def _advance(self, bar: Bar) -> _Signal:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = (open_price + high + low + close) / 4.0 if self.config.use_ohlc4 else close
        return self._signals.update(
            source=source,
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            use_fast_filter=self.config.use_fast_filter,
        )

    def _stop_hit(self, *, high: float, low: float, is_long: bool, is_short: bool) -> bool:
        if not self.config.use_stops:
            return False
        if is_long and self._long_stop is not None and low <= self._long_stop:
            return True
        return bool(is_short and self._short_stop is not None and high >= self._short_stop)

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

    def _close_all(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._long_stop = None
        self._short_stop = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals.reset()
        self._long_stop = None
        self._short_stop = None
