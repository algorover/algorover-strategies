from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "hull-moving-average-swing-trader"


def pine_round(value: float) -> int:
    """Return Pine v4 rounding for the non-negative lengths used here."""
    return math.floor(value + 0.5)


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a Pine-compatible WMA, or None before the window is complete."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


@dataclass(frozen=True)
class HullDecision:
    """Describe the four ordered Pine actions produced by one completed bar."""

    close_long: bool
    close_short: bool
    enter_long: bool
    enter_short: bool


def resolve_target(current: str, decision: HullDecision) -> str:
    """Apply Pine's close, long-entry, then short-entry statement order."""
    if current not in {"LONG", "SHORT", "FLAT"}:
        raise ValueError(f"Unsupported position side: {current}")
    target = current
    if (target == "LONG" and decision.close_long) or (target == "SHORT" and decision.close_short):
        target = "FLAT"
    if decision.enter_long:
        target = "LONG"
    if decision.enter_short:
        target = "SHORT"
    return target


class HullSwingSignal:
    """Evaluate the FMZ 365884 equations on a completed source-price series."""

    def __init__(self, hull_period: int) -> None:
        if hull_period < 1:
            raise ValueError("hull_period must be positive")
        self.hull_period = hull_period
        self.half_period = max(1, pine_round(hull_period / 2.0))
        self.root_period = max(1, pine_round(math.sqrt(hull_period)))
        self.prices: deque[float] = deque(maxlen=hull_period + 1)
        self.differences: deque[float] = deque(maxlen=self.root_period)
        self.previous_n1: float | None = None
        self.previous_price: float | None = None

    def update(self, price: float) -> HullDecision | None:
        """Return the close and entry flags, or None while either shifted WMA is cold."""
        prior_price = self.previous_price
        self.previous_price = price
        self.prices.append(price)

        price_values = list(self.prices)
        fast = weighted_moving_average(price_values, self.half_period)
        slow = weighted_moving_average(price_values, self.hull_period)
        if fast is None or slow is None:
            return None
        self.differences.append(2.0 * fast - slow)
        n1 = weighted_moving_average(list(self.differences), self.root_period)
        n2 = self.previous_n1
        self.previous_n1 = n1
        if n1 is None or n2 is None or prior_price is None or n1 == 0.0:
            return None

        hull_retracted = n2 - 2.0 if n1 > n2 else n2 + 2.0
        c1 = hull_retracted + n1 - price
        c2 = hull_retracted - n2 + price
        return HullDecision(
            close_long=price < c2,
            close_short=price > c2,
            enter_long=price > c2 and prior_price > c1,
            enter_short=price < c1 and prior_price < c2,
        )


def source_price(bar: Bar, name: str) -> float:
    """Return one of the price sources offered by the original Pine input."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    sources = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close * 2.0) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class HullMovingAverageSwingTraderConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Execution configuration for the FMZ 365884 strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 210
    source: str = "open"
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class HullMovingAverageSwingTrader(Strategy):
    """Trade the ordered close and reversal rules from FMZ strategy 365884.

    The source ``capital_pct=100`` percent-of-equity entry (notional 1x equity) maps to
    managed ``leverage`` 10 (venue setting) x ``order_fraction`` 0.1 of ``initial_capital``.
    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry to ``on_position_closed``, which opens only when the account is
    flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a signal bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HullMovingAverageSwingTraderConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> HullSwingSignal:
        """Return clean indicator state for startup and engine resets."""
        return HullSwingSignal(self.config.hull_period)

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
        price = source_price(bar, self.config.source)
        decision = self.signal.update(price)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if decision is None or self._has_pending_orders():
            return
        target = self._target_side(decision)
        if target is not None:
            self._set_position(target, price)

    def _target_side(self, decision: HullDecision) -> str | None:
        """Apply Pine's close, long-entry, then short-entry statement order."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        current = "LONG" if is_long else "SHORT" if is_short else "FLAT"
        target = resolve_target(current, decision)
        return None if target == current else target

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _set_position(self, target: str, price: float) -> None:
        """Submit ordered market actions to flatten, open, or reverse the position."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if target == "FLAT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        side = OrderSide.BUY if target == "LONG" else OrderSide.SELL
        reversing = (target == "LONG" and is_short) or (target == "SHORT" and is_long)
        if reversing:
            # Pine closes the named position before the opposite entry; open only once flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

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
        """Stop is rebuilt from the cached average entry each bar, so it survives restarts."""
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

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit the managed-size market entry for the requested side."""
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
