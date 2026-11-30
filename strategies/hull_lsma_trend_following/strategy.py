from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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


STRATEGY_SLUG = "hull-lsma-trend-following"


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a newest-weighted moving average after a complete window exists."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return the FMZ source's HMA built from three weighted averages."""
    if length < 1:
        raise ValueError("HMA length must be positive")
    half_length = max(1, int(length / 2))
    root_length = max(1, math.floor(math.sqrt(length) + 0.5))
    if len(values) < length + root_length - 1:
        return None
    synthetic: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        assert half is not None and full is not None
        synthetic.append(2.0 * half - full)
    return weighted_moving_average(synthetic, root_length)


def least_squares_moving_average(
    values: list[float],
    length: int,
    offset: int = 0,
) -> float | None:
    """Return Pine's linear-regression value at length minus one minus offset."""
    if length < 1:
        raise ValueError("LSMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denominator = sum((index - x_mean) ** 2 for index in range(length))
    slope = 0.0
    if denominator != 0.0:
        slope = sum(
            (index - x_mean) * (value - y_mean)
            for index, value in enumerate(window)
        ) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


def percentage_exit_reason(
    *,
    side: str,
    entry_price: float,
    high: float,
    low: float,
    close: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> str | None:
    """Evaluate the source's limit target and close-confirmed percentage stop.

    Levels are compared scaled by 100 to avoid float boundary misses.
    """
    if side == "LONG":
        if high * 100.0 >= entry_price * (100.0 + take_profit_pct):
            return "TAKE_PROFIT"
        if close * 100.0 < entry_price * (100.0 - stop_loss_pct):
            return "STOP_LOSS"
    elif side == "SHORT":
        if low * 100.0 <= entry_price * (100.0 - take_profit_pct):
            return "TAKE_PROFIT"
        if close * 100.0 > entry_price * (100.0 + stop_loss_pct):
            return "STOP_LOSS"
    else:
        raise ValueError(f"Unsupported position side: {side}")
    return None


class HullLsmaSignal:
    """Track completed bars and emit the source's HMA/LSMA crossover signals."""

    def __init__(
        self,
        *,
        hull_length: int,
        hull_length_multiplier: float,
        lsma_length: int,
        lsma_offset: int,
    ) -> None:
        effective_length = int(hull_length * hull_length_multiplier)
        if effective_length < 1:
            raise ValueError("effective Hull length must be positive")
        self.hull_length = effective_length
        self.lsma_length = lsma_length
        self.lsma_offset = lsma_offset
        capacity = max(
            effective_length + math.floor(math.sqrt(effective_length) + 0.5) + 2,
            lsma_length + 1,
        )
        self.values: deque[float] = deque(maxlen=capacity)
        self.hull_values: deque[float] = deque(maxlen=3)
        self.previous_lsma: float | None = None

    def update(self, value: float) -> str | None:
        """Return LONG or SHORT only on a qualifying completed-bar crossover."""
        self.values.append(value)
        samples = list(self.values)
        hull = hull_moving_average(samples, self.hull_length)
        lsma = least_squares_moving_average(samples, self.lsma_length, self.lsma_offset)
        if hull is None or lsma is None:
            return None
        self.hull_values.append(hull)
        if len(self.hull_values) < 3 or self.previous_lsma is None:
            self.previous_lsma = lsma
            return None

        previous_hull = self.hull_values[-2]
        older_hull = self.hull_values[0]
        trending_up = hull > older_hull
        crossed_above = lsma > hull and self.previous_lsma <= previous_hull
        crossed_below = lsma < hull and self.previous_lsma >= previous_hull
        self.previous_lsma = lsma
        if not trending_up and crossed_above:
            return "LONG"
        if trending_up and crossed_below:
            return "SHORT"
        return None


class HullLsmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 441063 HMA and LSMA trend-following configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "3-MINUTE-LAST-INTERNAL"
    hull_length: PositiveInt = 55
    hull_length_multiplier: PositiveFloat = 1.0
    lsma_length: PositiveInt = 25
    lsma_offset: int = 0
    take_profit_pct: PositiveFloat = 100.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0901


class HullLsmaTrendFollowing(Strategy):
    """Reverse on the FMZ source's counter-trend HMA/LSMA crossover signals.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry to ``on_position_closed``, which opens only when the
    account is flat with no pending orders (the source's doubled netting reversal order
    is not used). Target and stop are measured from the actual average entry price in the
    cache, so they are rebuilt after a restart; a net position without a strategy position
    record is closed. Every exit latches (cancel open orders, keep closing reduce-only)
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces fixed quantity),
    close-then-open reversal, effective stop_loss_pct default 5 (source 999 was inert),
    avg_px_open exit reference and exit latch.
    """

    def __init__(self, config: HullLsmaTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.take_profit_pct:
            raise ValueError("take_profit_pct must be at least 0.1")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def _new_signal(self) -> HullLsmaSignal:
        return HullLsmaSignal(
            hull_length=self.config.hull_length,
            hull_length_multiplier=self.config.hull_length_multiplier,
            lsma_length=self.config.lsma_length,
            lsma_offset=self.config.lsma_offset,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        side = self.signal.update(close)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_if_required(bar, close) or side is None or self._has_pending_orders():
            return
        self._enter(side, close)

    def _exit_if_required(self, bar: Bar, close: float) -> bool:
        """Return True while an exit is in progress (no entry on that path)."""
        position_side = None
        if self.portfolio.is_net_long(self.config.instrument_id):
            position_side = "LONG"
        elif self.portfolio.is_net_short(self.config.instrument_id):
            position_side = "SHORT"
        if self._exit_pending:
            return self._latch_exit(position_side is not None)
        if position_side is None:
            return False
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return self._latch_exit(True)
        reason = percentage_exit_reason(
            side=position_side,
            entry_price=entry,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
        )
        if reason is None:
            return False
        return self._latch_exit(True)

    def _entry_price(self) -> float | None:
        """Actual average fill from the cache; survives restarts without local state."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: str, reference_price: float) -> None:
        """Ignore same-side signals; close an opposite position first, open once flat."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, reference_price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, reference_price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._open(side, price)

    def _open(self, side: str, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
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

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
