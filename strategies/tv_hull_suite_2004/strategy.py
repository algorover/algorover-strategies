from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _pine_length(value: float) -> int:
    """Convert a computed Pine length to the integer accepted by its indicators."""
    return max(1, math.floor(value))


def _pine_round(value: float) -> int:
    """Round a positive value using Pine's half-up behavior."""
    return max(1, math.floor(value + 0.5))


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a WMA where the newest observation has the greatest weight."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def exponential_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible EMA seeded by the first complete simple average."""
    if length < 1:
        raise ValueError("EMA length must be positive")
    if len(values) < length:
        return None
    value = sum(values[:length]) / length
    alpha = 2.0 / (length + 1.0)
    for observation in values[length:]:
        value = alpha * observation + (1.0 - alpha) * value
    return value


def _composed_average(
    values: list[float],
    *,
    inner_lengths: tuple[int, ...],
    coefficients: tuple[float, ...],
    outer_length: int,
    average,
) -> float | None:
    """Apply inner averages per bar, then average their linear combination."""
    required = max(inner_lengths) + outer_length - 1
    if len(values) < required:
        return None
    synthetic: list[float] = []
    for end in range(len(values) - outer_length + 1, len(values) + 1):
        prefix = values[:end]
        components = [average(prefix, length) for length in inner_lengths]
        if any(component is None for component in components):
            return None
        synthetic.append(
            sum(coefficient * component for coefficient, component in zip(coefficients, components))  # type: ignore[arg-type]
        )
    return average(synthetic, outer_length)


def hull_average(values: list[float], length: int, mode: str) -> float | None:
    """Return the selected HMA, THMA, or EHMA value from the source source."""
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
    """Return one of the eight source series exposed by the original strategy."""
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


class HullSuiteSignal:
    """Track completed sources and return LONG or SHORT from the two-bar Hull slope."""

    def __init__(self, *, length: int, mode: str) -> None:
        if mode not in {"Hma", "Thma", "Ehma"}:
            raise ValueError(f"Unsupported Hull mode: {mode}")
        self.length = length
        self.mode = mode
        capacity = length * 3 + _pine_round(math.sqrt(length)) + 4
        self.sources: deque[float] = deque(maxlen=capacity)
        self.hull_values: deque[float] = deque(maxlen=3)

    def update(self, source: float) -> str | None:
        """Return the current direction once the Hull value and its two-bar lag exist."""
        self.sources.append(source)
        current = hull_average(list(self.sources), self.length, self.mode)
        if current is None:
            return None
        self.hull_values.append(current)
        if len(self.hull_values) < 3:
            return None
        if self.hull_values[-1] > self.hull_values[0]:
            return "LONG"
        if self.hull_values[-1] < self.hull_values[0]:
            return "SHORT"
        return None


STRATEGY_SLUG = "hull-suite-strategy"


class TvHullSuite2004Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Pine Hull Suite bar and execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "30-MINUTE-LAST-INTERNAL"
    source: str = "close"
    mode: str = "Hma"
    length: PositiveInt = 55
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 6
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.5e-05


class TvHullSuite2004(Strategy):
    """Follow the selected Hull slope with one net position.

    Managed runtime: every opening goes through the shared capital-fraction decision
    with the Runtime exposure snapshot (the legacy fixed 1-unit order maps to
    ``order_fraction``). A slope change closes the open position reduce-only first and
    opens the new side only in ``on_position_closed`` once actually flat with no
    pending orders; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) is measured from the actual average
    fill on completed bars and latches (cancel orders, keep closing reduce-only) until
    flat with nothing pending. An open position without a strategy position record is
    closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: TvHullSuite2004Config) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> HullSuiteSignal:
        """Return clean signal state for startup and engine resets."""
        return HullSuiteSignal(length=self.config.length, mode=self.config.mode)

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
        side = self.signal.update(source)
        if not allow_orders:
            return
        # A deferred flip entry belongs to the bar that produced it only.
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
            is_long = is_short = in_position = False
        if side is None or self._has_pending_orders():
            return
        self._enter(side, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: str, price: float, *, is_long: bool, is_short: bool) -> None:
        """Ignore repeated same-side entries; close an opposite position before opening."""
        assert self.instrument is not None
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        order_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (order_side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(order_side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
