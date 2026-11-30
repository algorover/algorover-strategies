from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def stochastic_value(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    length: int,
) -> float | None:
    """Return the raw stochastic value for the latest complete window."""
    if len(highs) < length or len(lows) < length or len(closes) < length:
        return None
    highest = max(highs[-length:])
    lowest = min(lows[-length:])
    price_range = highest - lowest
    if price_range == 0.0:
        return None
    return 100.0 * (closes[-1] - lowest) / price_range


def confirmed_fractal(values: Sequence[float], pattern: int, *, upper: bool) -> float | None:
    """Return the newly confirmed Pine fractal, excluding the current bar."""
    required = 2 * pattern + 2
    if len(values) < required:
        return None
    pivot = values[-(pattern + 2)]
    recent = [values[-(offset + 1)] for offset in range(1, pattern + 1)]
    older = [values[-(offset + 1)] for offset in range(pattern + 2, 2 * pattern + 2)]
    if upper:
        return pivot if all(value < pivot for value in recent + older) else None
    return pivot if all(value > pivot for value in recent + older) else None


class DualReversalSignalState:
    """Stateful reproduction of the two persistent Pine component signals."""

    def __init__(
        self,
        *,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        pattern: int,
        trade_reverse: bool,
    ) -> None:
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.pattern = pattern
        self.trade_reverse = trade_reverse
        capacity = max(length + k_smoothing + d_length + 2, 2 * pattern + 3)
        self.highs: deque[float] = deque(maxlen=capacity)
        self.lows: deque[float] = deque(maxlen=capacity)
        self.closes: deque[float] = deque(maxlen=capacity)
        self.raw_stoch: deque[float | None] = deque(maxlen=k_smoothing)
        self.fast_stoch: deque[float | None] = deque(maxlen=d_length)
        self.reversal_position = 0
        self.band_position = 0
        self.upper_band: float | None = None
        self.lower_band: float | None = None

    @staticmethod
    def _complete_average(values: Sequence[float | None], length: int) -> float | None:
        if len(values) < length:
            return None
        window = values[-length:]
        if any(value is None for value in window):
            return None
        return sum(value for value in window if value is not None) / length

    def update(self, high: float, low: float, close: float) -> int:
        """Advance one closed bar and return the combined desired position."""
        previous_closes = list(self.closes)
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        raw = stochastic_value(list(self.highs), list(self.lows), list(self.closes), self.length)
        self.raw_stoch.append(raw)
        fast = self._complete_average(list(self.raw_stoch), self.k_smoothing)
        self.fast_stoch.append(fast)
        slow = self._complete_average(list(self.fast_stoch), self.d_length)

        if len(previous_closes) >= 2 and fast is not None and slow is not None:
            two_back, previous = previous_closes[-2], previous_closes[-1]
            if two_back < previous and close > previous and fast < slow and fast > self.level:
                self.reversal_position = 1
            elif two_back > previous and close < previous and fast > slow and fast < self.level:
                self.reversal_position = -1

        new_upper = confirmed_fractal(list(self.highs), self.pattern, upper=True)
        new_lower = confirmed_fractal(list(self.lows), self.pattern, upper=False)
        if new_upper is not None:
            self.upper_band = new_upper
        if new_lower is not None:
            self.lower_band = new_lower
        if self.upper_band is not None and close > self.upper_band:
            self.band_position = 1
        elif self.lower_band is not None and close < self.lower_band:
            self.band_position = -1

        desired = self.reversal_position if self.reversal_position == self.band_position else 0
        return -desired if self.trade_reverse else desired

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.raw_stoch.clear()
        self.fast_stoch.clear()
        self.reversal_position = 0
        self.band_position = 0
        self.upper_band = None
        self.lower_band = None


STRATEGY_SLUG = "dual-reversal-oscillating-band-trend-following"


class DualReversalOscillatingBandTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 15
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    pattern: PositiveInt = 1
    trade_reverse: bool = False
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualReversalOscillatingBandTrendFollowing(Strategy):
    """Combine a persistent 123 reversal signal with Fractal Chaos Bands.

    This is a native bar-based port of FMZ strategy 439996. It preserves the
    source 1-hour bar cadence and immediate position closure on signal disagreement.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A combined-state reversal closes the position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; the stopped side is not re-entered until the combined state leaves
    that side.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, exit latch and same-side re-entry block after a stop.
    """

    def __init__(self, config: DualReversalOscillatingBandTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = DualReversalSignalState(
            length=int(config.length),
            k_smoothing=int(config.k_smoothing),
            d_length=int(config.d_length),
            level=float(config.level),
            pattern=int(config.pattern),
            trade_reverse=config.trade_reverse,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_signal = 0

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
        desired = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_signal = 1 if is_long else -1
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending():
            return
        if self._blocked_signal and desired != self._blocked_signal:
            self._blocked_signal = 0
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._blocked_signal:
            # Same side as the stopped position: wait until the combined state leaves it.
            return
        close = bar.close.as_double()
        if desired == 1 and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif desired == -1 and not is_short:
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

    def _advance(self, bar: Bar) -> int:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_signal = 0
