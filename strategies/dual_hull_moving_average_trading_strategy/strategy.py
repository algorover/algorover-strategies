from __future__ import annotations

from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "dual-hull-moving-average-trading-strategy"


def _pine_length(value: float) -> int:
    """Convert a positive computed Pine length to an indicator period."""
    return max(1, math.floor(value))


def _pine_round(value: float) -> int:
    """Round a positive value with Pine's half-up behavior."""
    return max(1, math.floor(value + 0.5))


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a WMA with the greatest weight on the newest observation."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def exponential_moving_average(values: list[float], length: int) -> float | None:
    """Return a Pine-compatible EMA seeded by the first complete SMA."""
    if length < 1:
        raise ValueError("EMA length must be positive")
    if len(values) < length:
        return None
    result = sum(values[:length]) / length
    alpha = 2.0 / (length + 1.0)
    for observation in values[length:]:
        result = alpha * observation + (1.0 - alpha) * result
    return result


def _composed_average(
    values: list[float],
    *,
    inner_lengths: tuple[int, ...],
    coefficients: tuple[float, ...],
    outer_length: int,
    average,
) -> float | None:
    """Average a linear combination of complete inner-average series."""
    first_complete = max(inner_lengths)
    if len(values) < first_complete + outer_length - 1:
        return None
    synthetic: list[float] = []
    for end in range(first_complete, len(values) + 1):
        prefix = values[:end]
        components = [average(prefix, length) for length in inner_lengths]
        if any(component is None for component in components):
            continue
        synthetic.append(
            sum(coefficient * component for coefficient, component in zip(coefficients, components))  # type: ignore[arg-type]
        )
    return average(synthetic, outer_length)


def hull_average(values: list[float], length: int, mode: str) -> float | None:
    """Return the selected HMA, THMA, or EHMA value from the FMZ formula."""
    if length < 1:
        raise ValueError("Hull length must be positive")
    if mode == "Hma":
        return _composed_average(
            values,
            inner_lengths=(_pine_length(length / 2.0), length),
            coefficients=(2.0, -1.0),
            outer_length=_pine_round(math.sqrt(length)),
            average=weighted_moving_average,
        )
    if mode == "Ehma":
        return _composed_average(
            values,
            inner_lengths=(_pine_length(length / 2.0), length),
            coefficients=(2.0, -1.0),
            outer_length=_pine_round(math.sqrt(length)),
            average=exponential_moving_average,
        )
    if mode == "Thma":
        adjusted = _pine_length(length / 2.0)
        return _composed_average(
            values,
            inner_lengths=(
                _pine_length(adjusted / 3.0),
                _pine_length(adjusted / 2.0),
                adjusted,
            ),
            coefficients=(3.0, -1.0, -1.0),
            outer_length=adjusted,
            average=weighted_moving_average,
        )
    raise ValueError(f"Unsupported Hull mode: {mode}")


def select_source(open_price: float, high: float, low: float, close: float, name: str) -> float:
    """Return one of the eight source series exposed by the FMZ strategy."""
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


class HullSlopeSignal:
    """Return long-entry or long-exit intent from the two-bar Hull slope."""

    def __init__(self, *, length: int, mode: str) -> None:
        if length < 1:
            raise ValueError("Hull length must be positive")
        if mode not in {"Hma", "Thma", "Ehma"}:
            raise ValueError(f"Unsupported Hull mode: {mode}")
        self.length = length
        self.mode = mode
        self.sources: list[float] = []
        self.hull_values: list[float] = []

    def update(self, source: float) -> str | None:
        """Return ENTER_LONG, EXIT_LONG, or None after a completed bar."""
        self.sources.append(source)
        current = hull_average(self.sources, self.length, self.mode)
        if current is None:
            return None
        self.hull_values.append(current)
        if len(self.hull_values) < 3:
            return None
        if self.hull_values[-1] > self.hull_values[-3]:
            return "ENTER_LONG"
        if self.hull_values[-1] < self.hull_values[-3]:
            return "EXIT_LONG"
        return None


class DualHullMovingAverageStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Bar, Hull signal, and execution configuration for FMZ 434954."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    source: str = "close"
    mode: str = "Hma"
    length: PositiveInt = 55
    warmup_days: PositiveInt = 65
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.5065e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00011


class DualHullMovingAverageStrategy(Strategy):
    """Stay long while Hull rises over two bars and exit when it falls.

    Strategy Refactor V3 (2026-09-25): every opening order is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current equity, gross
    position and reserved opening orders). The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. After a loss exit, re-entry in the stopped direction waits until the stance changes.
    """

    def __init__(self, config: DualHullMovingAverageStrategyConfig) -> None:
        super().__init__(config)
        if config.source not in {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}:
            raise ValueError(f"Unsupported price source: {config.source}")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._stopped_side = 0
        self.signal = self._new_signal()

    def _new_signal(self) -> HullSlopeSignal:
        """Return clean signal state for startup and engine resets."""
        return HullSlopeSignal(length=self.config.length, mode=self.config.mode)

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
        source = select_source(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            self.config.source,
        )
        intent = self.signal.update(source)
        if not allow_orders:
            return
        if self._risk_exit_active(bar) or intent is None or self._has_pending():
            return
        # Long-only stance: a rising Hull holds long, a falling Hull flattens.
        self._rebalance(1 if intent == "ENTER_LONG" else 0, bar.close.as_double())

    def _has_pending(self) -> bool:
        """Return whether this strategy already has an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit one long market order sized by the managed decision."""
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

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assumes flat."""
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

    def _rebalance(self, desired: int, close: float) -> None:
        """Target stance: 0 flattens; an opposite side closes first and opens on close."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired != self._stopped_side:
            self._stopped_side = 0
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        if desired == self._stopped_side:
            # No re-entry into the stopped direction until the stance changes.
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _risk_exit_active(self, bar: Bar) -> bool:
        """Apply the loss exit and the persistent exit latch; True while exiting."""
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._stopped_side = 1 if is_long else -1
            self._exit_pending = True
        if not self._exit_pending:
            return False
        return self._latch_exit(in_position)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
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
        """Completed-bar loss check against the actual average fill (scaled by 100)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it unprotected.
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

    def on_position_closed(self, event) -> None:
        """Open a deferred flip only once actually flat with no pending orders."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._stopped_side = 0
        self.signal = self._new_signal()
