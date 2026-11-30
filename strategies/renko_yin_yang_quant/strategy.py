from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "renko-yin-yang-quant"

class RenkoState:
    """Maintain the source ATR and its separate close/open Renko series."""

    def __init__(self, atr_period: int) -> None:
        if atr_period <= 0:
            raise ValueError("atr_period must be positive")
        self.atr_period = atr_period
        self._true_ranges: deque[float] = deque(maxlen=atr_period)
        self._previous_close: float | None = None
        self._atr: float | None = None
        self.close_renko = 0.0
        self.open_renko = 0.0

    @property
    def ready(self) -> bool:
        """Return whether the ATR seed and both Renko series are available."""
        return self._atr is not None

    def update(self, open_price: float, high: float, low: float, close: float) -> int:
        """Update one source bar and return 1 for green, -1 for red, or 0."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) < self.atr_period:
                return 0
            self._atr = sum(self._true_ranges) / self.atr_period
        else:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        self.close_renko = self._step(self.close_renko, close, self._atr)
        self.open_renko = self._step(self.open_renko, open_price, self._atr)
        if self.open_renko < self.close_renko:
            return 1
        if self.open_renko > self.close_renko:
            return -1
        return 0

    @staticmethod
    def _step(previous: float, price: float, atr: float) -> float:
        # Pine moves each recursive series by no more than one current ATR per bar.
        if price > previous + atr:
            return previous + atr
        if price < previous - atr:
            return previous - atr
        return previous


def transition_signal(previous_color: int, current_color: int) -> int:
    """Return a source entry signal only when the plotted color changes."""
    if current_color in (-1, 1) and current_color != previous_color:
        return current_color
    return 0


class RenkoYinYangQuantConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RenkoYinYangQuant(Strategy):
    """Trade color reversals from the source ATR-based synthetic Renko series.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the source fixed order cash). With shorts
    enabled, a reversal closes the open position reduce-only first; the new side is
    deferred to ``on_position_closed`` and opens only once flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, flat/pending-guarded
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RenkoYinYangQuantConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._renko = RenkoState(config.atr_period)
        self._previous_color = 0
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self._exit_pending = False
        self._stopping = False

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
            self._previous_color = self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        color, signal = self._signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry_side = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return

        # The source closes positions on every opposite color, not only transitions.
        closing = False
        if color == -1 and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long, closing = False, True
        elif color == 1 and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short, closing = False, True

        close = bar.close.as_double()
        if signal == 1 and not is_long:
            self._set_position(OrderSide.BUY, close, opposite_open=is_short, closing=closing)
        elif signal == -1 and self.config.allow_short and not is_short:
            self._set_position(OrderSide.SELL, close, opposite_open=is_long, closing=closing)

    def _signal(self, bar: Bar) -> tuple[int, int]:
        """Advance the Renko state and return the bar color and its transition signal."""
        color = self._update_state(bar)
        signal = transition_signal(self._previous_color, color)
        self._previous_color = color
        return color, signal

    def _set_position(
        self, side: OrderSide, price: float, *, opposite_open: bool, closing: bool,
    ) -> None:
        """Close any opposite position first; open only once flat (see on_position_closed)."""
        if opposite_open or closing:
            self._pending_entry_side = side
            self._pending_entry_price = price
            if opposite_open and not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _update_state(self, bar: Bar) -> int:
        return self._renko.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        quantity = self._quantity(reference_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def on_position_closed(self, event) -> None:
        """Submit a deferred reversal only after the prior position is flat."""
        if self._stopping or self._pending_entry_side is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        self._pending_entry_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._pending_entry_price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry_side = None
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
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._stopping = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._renko = RenkoState(self.config.atr_period)
        self._previous_color = 0
        self._pending_entry_side = None
        self._exit_pending = False
        self._stopping = False
