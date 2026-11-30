from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor, sqrt
from typing import Iterable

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


STRATEGY_SLUG = "dual-moving-average-golden-cross"


def _stop_breached(
    entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Return True when a completed bar breaches the percent stop from the actual entry.

    Compared scaled by 100 so an exact touch is not missed through float rounding; an
    unknown entry fails closed (exit rather than hold unprotected).
    """
    if entry is None:
        return True
    if is_long:
        return low * 100.0 <= entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= entry * (100.0 + stop_loss_pct)

def _pine_round(value: float) -> int:
    """Round a positive value with PineScript's half-up behavior."""
    return floor(value + 0.5)


def _weighted_average(values: Iterable[float], length: int) -> float | None:
    """Return a linearly weighted average with the newest value weighted most."""
    window = list(values)
    if length <= 0 or len(window) < length:
        return None
    selected = window[-length:]
    denominator = length * (length + 1) / 2.0
    return sum((index + 1) * value for index, value in enumerate(selected)) / denominator


def _volume_weighted_average(
    closes: Iterable[float],
    volumes: Iterable[float],
    length: int,
) -> float | None:
    """Return the source-compatible VWMA or None before it is initialized."""
    close_window = list(closes)
    volume_window = list(volumes)
    if length <= 0 or len(close_window) < length or len(volume_window) < length:
        return None
    selected_closes = close_window[-length:]
    selected_volumes = volume_window[-length:]
    volume_sum = sum(selected_volumes)
    if volume_sum == 0.0:
        return None
    return sum(price * volume for price, volume in zip(selected_closes, selected_volumes)) / volume_sum


def _trade_decision(
    direction: int,
    hull_value: float,
    filter_value: float,
    *,
    is_long: bool,
    is_short: bool,
) -> tuple[bool, int]:
    """Return whether to close and the requested entry direction.

    The entry direction is 1 for long, -1 for short, and 0 for no entry.
    This keeps source ordering explicit: an opposing position is closed before
    the same bar may submit a filtered reversal entry.
    """
    if direction > 0:
        return is_short, 1 if not is_long and hull_value < filter_value else 0
    if direction < 0:
        return is_long, -1 if not is_short and hull_value > filter_value else 0
    return False, 0


class _SourceSignal:
    """Maintain the PineScript Hull-style slope and triple-length VWMA filter."""

    def __init__(self, hull_cross_length: int, vwma_length: int) -> None:
        self.hull_cross_length = hull_cross_length
        self.vwma_length = vwma_length
        maximum = max(hull_cross_length + _pine_round(sqrt(hull_cross_length)), 3 * vwma_length)
        self.closes: deque[float] = deque(maxlen=maximum + 2)
        self.volumes: deque[float] = deque(maxlen=maximum + 2)
        self.differences: deque[float] = deque(maxlen=_pine_round(sqrt(hull_cross_length)) + 2)
        self.previous_hull: float | None = None

    def update(self, close: float, volume: float) -> tuple[int, float, float] | None:
        """Advance one bar and return direction, Hull value, and VWMA filter."""
        self.closes.append(close)
        self.volumes.append(volume)
        half_length = _pine_round(self.hull_cross_length / 2.0)
        fast = _weighted_average(self.closes, half_length)
        slow = _weighted_average(self.closes, self.hull_cross_length)
        if fast is not None and slow is not None:
            self.differences.append(2.0 * fast - slow)

        hull = _weighted_average(
            self.differences,
            _pine_round(sqrt(self.hull_cross_length)),
        )
        filter_value = _volume_weighted_average(
            self.closes,
            self.volumes,
            3 * self.vwma_length,
        )
        if hull is None or filter_value is None:
            return None

        direction = 0
        if self.previous_hull is not None:
            if hull > self.previous_hull:
                direction = 1
            elif hull < self.previous_hull:
                direction = -1
        self.previous_hull = hull
        return direction, hull, filter_value


class DualMovingAverageGoldenCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_ma_length: PositiveInt = 420
    hull_cross_length: PositiveInt = 3
    vwma_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 18
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAverageGoldenCross(Strategy):
    """Trade the source Hull-style slope with its volume-weighted filter.

    The source's 420-bar input only affects a color value that is not used by
    its orders. It remains configurable to preserve the published interface,
    while order signals use the 3-bar Hull-style series and 42-bar VWMA exactly.

    Strategy Refactor V3: the source full-balance sizing is replaced by the shared
    managed capital-fraction decision with the Runtime exposure snapshot. An
    opposing slope closes reduce-only first; a filtered reversal entry opens only
    from ``on_position_closed`` once flat with nothing pending (the source submitted
    the close and the new entry together). The source defines no loss exit; V3 adds
    ``stop_loss_pct`` from the actual average entry price, checked on completed
    bars, with a persistent reduce-only exit latch.
    """

    def __init__(self, config: DualMovingAverageGoldenCrossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _SourceSignal(
            hull_cross_length=int(config.hull_cross_length),
            vwma_length=int(config.vwma_length),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return

        values = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if values is None or self._has_pending():
            return
        direction, hull_value, filter_value = values
        should_close, entry_direction = _trade_decision(
            direction,
            hull_value,
            filter_value,
            is_long=is_long,
            is_short=is_short,
        )
        side = None
        if entry_direction > 0:
            side = OrderSide.BUY
        elif entry_direction < 0:
            side = OrderSide.SELL
        close = bar.close.as_double()
        if should_close:
            # Close the opposite position first; a reversal opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        return _stop_breached(
            self._entry_reference(), bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct), is_long=is_long,
        )

    def _advance(self, bar: Bar) -> tuple[int, float, float] | None:
        return self._signal.update(
            bar.close.as_double(),
            bar.volume.as_double(),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_reference(self) -> float | None:
        """Return the actual average entry price of the strategy position, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        return entry if entry > 0.0 else None

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot (never assumes flat)."""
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
