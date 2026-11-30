from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "halftrend-hema-sma-false-signals"


class _SimpleMovingAverage:
    """Calculate a fixed-period arithmetic mean from closed-bar values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period

    def reset(self) -> None:
        self._values.clear()


class _WeightedMovingAverage:
    """Calculate the linearly weighted average used by Pine ta.wma."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        denominator = self.period * (self.period + 1) / 2
        return sum(
            item * weight for weight, item in enumerate(self._values, start=1)
        ) / denominator

    def reset(self) -> None:
        self._values.clear()


class _ExponentialMovingAverage:
    """Calculate the recursively seeded average used by Pine ta.ema."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _HullEstimate:
    """Calculate the source HEMA as three WMA units minus two EMA units."""

    def __init__(self, length: int) -> None:
        # The source default divides an even length by two before both averages.
        period = max(1, length // 2)
        self._wma = _WeightedMovingAverage(period)
        self._ema = _ExponentialMovingAverage(period)

    def update(self, close: float) -> float | None:
        weighted = self._wma.update(close)
        exponential = self._ema.update(close)
        if weighted is None:
            return None
        return 3.0 * weighted - 2.0 * exponential

    def reset(self) -> None:
        self._wma.reset()
        self._ema.reset()


class _Halftrend:
    """Maintain the recursive HalfTrend state and emit only trend transitions."""

    def __init__(self, amplitude: int) -> None:
        self.amplitude = amplitude
        self._highs: deque[float] = deque(maxlen=amplitude)
        self._lows: deque[float] = deque(maxlen=amplitude)
        self.trend = 0
        self.next_trend = 0
        self.max_low_price: float | None = None
        self.min_high_price: float | None = None
        self.previous_high: float | None = None
        self.previous_low: float | None = None

    def update(self, high: float, low: float, close: float) -> str | None:
        """Update one bar and return BUY, SELL, or no transition."""
        if self.max_low_price is None:
            self.max_low_price = low
            self.min_high_price = high

        self._highs.append(high)
        self._lows.append(low)
        high_price = max(self._highs)
        low_price = min(self._lows)
        high_mean = sum(self._highs) / len(self._highs)
        low_mean = sum(self._lows) / len(self._lows)
        previous_trend = self.trend

        if self.next_trend == 1:
            self.max_low_price = max(low_price, self.max_low_price)
            if (
                self.previous_low is not None
                and high_mean < self.max_low_price
                and close < self.previous_low
            ):
                self.trend = 1
                self.next_trend = 0
                self.min_high_price = high_price
        else:
            assert self.min_high_price is not None
            self.min_high_price = min(high_price, self.min_high_price)
            if (
                self.previous_high is not None
                and low_mean > self.min_high_price
                and close > self.previous_high
            ):
                self.trend = 0
                self.next_trend = 1
                self.max_low_price = low_price

        self.previous_high = high
        self.previous_low = low
        if self.trend == 0 and previous_trend == 1:
            return "BUY"
        if self.trend == 1 and previous_trend == 0:
            return "SELL"
        return None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.trend = 0
        self.next_trend = 0
        self.max_low_price = None
        self.min_high_price = None
        self.previous_high = None
        self.previous_low = None


class HalftrendHemaSmaSignal:
    """Combine HalfTrend transitions with the source HEMA and SMA filters."""

    def __init__(
        self,
        sma_length: int,
        hema_length: int,
        amplitude: int,
        full_candle_outside: bool,
    ) -> None:
        self._sma = _SimpleMovingAverage(sma_length)
        self._hema = _HullEstimate(hema_length)
        self._halftrend = _Halftrend(amplitude)
        self.full_candle_outside = full_candle_outside
        self.sma: float | None = None
        self.hema: float | None = None

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
        sma_source: float,
    ) -> str | None:
        """Update one closed bar and return LONG, SHORT, or no entry signal."""
        transition = self._halftrend.update(high, low, close)
        self.sma = self._sma.update(sma_source)
        self.hema = self._hema.update(close)
        if self.sma is None or self.hema is None or transition is None:
            return None

        lower_edge = low if self.full_candle_outside else min(open_price, close)
        upper_edge = high if self.full_candle_outside else max(open_price, close)
        if transition == "BUY":
            if self.hema > self.sma and lower_edge > self.hema and upper_edge > self.hema:
                return "LONG"
        elif self.hema < self.sma and lower_edge < self.hema and upper_edge < self.hema:
            return "SHORT"
        return None

    def reset(self) -> None:
        self._sma.reset()
        self._hema.reset()
        self._halftrend.reset()
        self.sma = None
        self.hema = None


class HalftrendHemaSmaFalseSignalsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the migrated HalfTrend, HEMA, and SMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    full_candle_outside: bool = False
    sma_length: PositiveInt = 150
    sma_source: str = "close"
    sma_offset: int = 6
    hema_length: PositiveInt = 50
    amplitude: PositiveInt = 1
    channel_deviation: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0025


class HalftrendHemaSmaFalseSignals(Strategy):
    """Trade FMZ strategy 362667 signals on closed external bars.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the legacy fixed 1-unit quantity). A signal
    against an open position closes it reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders, instead of
    the source's single netting reversal order. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HalftrendHemaSmaFalseSignalsConfig) -> None:
        super().__init__(config)
        if config.sma_source not in {
            "close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"
        }:
            raise ValueError("Unsupported SMA source")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal = HalftrendHemaSmaSignal(
            config.sma_length,
            config.hema_length,
            config.amplitude,
            config.full_candle_outside,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        direction = self._update_signal(bar)
        trade_id = self.config.instrument_id
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction is None or self._has_pending_orders():
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if side == OrderSide.BUY:
            if is_long:
                return
            if is_short:
                self._flip(side, close)
                return
        else:
            if is_short:
                return
            if is_long:
                self._flip(side, close)
                return
        self._enter(side, close)

    def _update_signal(self, bar: Bar) -> str | None:
        return self.signal.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            self._source_price(bar),
        )

    def _source_price(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        sources = {
            "close": close,
            "high": high,
            "low": low,
            "open": open_price,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + 2.0 * close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        return sources[self.config.sma_source]

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
