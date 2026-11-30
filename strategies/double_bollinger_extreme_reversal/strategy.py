from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import fsum
from math import sqrt
from typing import Iterable

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class BollingerLevels:
    """Hold the two Bollinger envelopes calculated for one completed bar."""

    upper_two: float
    lower_two: float
    upper_three: float
    lower_three: float


def bollinger_levels(values: Iterable[float]) -> BollingerLevels:
    """Return population-standard-deviation bands matching Pine ``ta.stdev``."""
    samples = tuple(float(value) for value in values)
    if not samples:
        raise ValueError("values must not be empty")
    mean = fsum(samples) / len(samples)
    variance = fsum((value - mean) ** 2 for value in samples) / len(samples)
    deviation = sqrt(variance)
    return BollingerLevels(
        upper_two=mean + 2.0 * deviation,
        lower_two=mean - 2.0 * deviation,
        upper_three=mean + 3.0 * deviation,
        lower_three=mean - 3.0 * deviation,
    )


def crossing_signals(
    *,
    previous_close: float,
    previous_levels: BollingerLevels,
    close: float,
    levels: BollingerLevels,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long exit, and short exit signals."""
    enter_long = close > levels.lower_three and previous_close <= previous_levels.lower_three
    enter_short = close < levels.upper_three and previous_close >= previous_levels.upper_three
    exit_long = close > levels.upper_two and previous_close <= previous_levels.upper_two
    exit_short = close < levels.lower_two and previous_close >= previous_levels.lower_two
    return enter_long, enter_short, exit_long, exit_short


def decide_action(
    *,
    is_long: bool,
    is_short: bool,
    enter_long: bool,
    enter_short: bool,
    exit_long: bool,
    exit_short: bool,
) -> str | None:
    """Apply Pine entry-before-close ordering to the current net position."""
    if is_long:
        if enter_short:
            return "reverse_short"
        if exit_long:
            return "exit"
        return None
    if is_short:
        if enter_long:
            return "reverse_long"
        if exit_short:
            return "exit"
        return None
    if enter_long:
        return "enter_long"
    if enter_short:
        return "enter_short"
    return None


STRATEGY_SLUG = "double-bollinger-extreme-reversal"


class DoubleBollingerExtremeReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the double Bollinger extreme reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.64
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DoubleBollingerExtremeReversal(Strategy):
    """Trade reversals from three-deviation bands toward two-deviation bands.

    The strategy evaluates completed hourly closes. A close crossing upward
    through the lower three-deviation band enters long, while a close crossing
    downward through the upper three-deviation band enters short. The matching
    two-deviation band closes each position.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. An opposite entry closes the open position
    reduce-only first and defers the new side until ``on_position_closed`` proves
    the account flat with no pending orders (the source reversed with one netting
    order). The added ``stop_loss_pct`` loss exit closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed 1.0 quantity
    mapped to order_fraction), close-then-open reversal, stop_loss_pct and exit latch.
    """

    def __init__(self, config: DoubleBollingerExtremeReversalConfig) -> None:
        super().__init__(config)
        if config.length < 2:
            raise ValueError("length must be at least 2")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )

        required = self.signal_bar_type.spec.timedelta * (config.length + 1)
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

        self._closes: deque[float] = deque(maxlen=config.length)
        self._previous_close: float | None = None
        self._previous_levels: BollingerLevels | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_close(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        signals = self._process_close(close, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._risk_guard(bar.high.as_double(), bar.low.as_double()):
            return
        if signals is None or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        action = decide_action(
            is_long=is_long,
            is_short=is_short,
            enter_long=signals[0],
            enter_short=signals[1],
            exit_long=signals[2],
            exit_short=signals[3],
        )
        if action == "exit":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action in {"enter_long", "reverse_long"}:
            self._open_when_flat(OrderSide.BUY, close)
        elif action in {"enter_short", "reverse_short"}:
            self._open_when_flat(OrderSide.SELL, close)

    def _process_close(
        self, close: float, *, trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        self._closes.append(close)
        if len(self._closes) < self.config.length:
            return None
        levels = bollinger_levels(self._closes)

        if self._previous_close is None or self._previous_levels is None:
            self._previous_close = close
            self._previous_levels = levels
            return None

        signals = crossing_signals(
            previous_close=self._previous_close,
            previous_levels=self._previous_levels,
            close=close,
            levels=levels,
        )
        self._previous_close = close
        self._previous_levels = levels
        return signals if trade else None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _risk_guard(self, high: float, low: float) -> bool:
        """Apply the loss exit and exit latch; True while an exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open_when_flat(self, side: OrderSide, price: float) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending_orders():
            self._enter(side, price)
            return
        self._deferred_entry = (side, price)
        if not self._has_pending_orders():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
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
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._closes.clear()
        self._previous_close = None
        self._previous_levels = None
        self._exit_pending = False
        self._deferred_entry = None
