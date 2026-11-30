from __future__ import annotations

from typing import NamedTuple

from nautilus_trader.config import PositiveFloat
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


STRATEGY_SLUG = "three-line-breakout-strategy"


class LineBreakState(NamedTuple):
    """Store the prior Pine series values needed by the next completed bar."""

    trend: int
    xu: float
    xu1: float
    xu2: float
    xu3: float


def update_line_break_state(
    close: float,
    previous: LineBreakState | None,
) -> LineBreakState:
    """Return the state produced by one completed bar.

    Pine declarations are evaluated on every bar, so all four price series
    begin at the current close before branch assignments are applied. The
    missing history on the first bar follows Pine's false conditional path.
    """
    if close <= 0.0:
        raise ValueError("close must be positive")

    xu = close
    xu1 = close
    xu2 = close
    xu3 = close

    if previous is None:
        return LineBreakState(trend=-1, xu=xu, xu1=xu1, xu2=xu2, xu3=xu3)

    if previous.trend == 1:
        if close > previous.xu:
            xu3 = previous.xu2
            xu2 = previous.xu1
            xu1 = previous.xu
            trend = 1
        elif close < previous.xu3:
            xu3 = previous.xu1
            xu2 = previous.xu1
            xu1 = previous.xu1
            trend = -1
        else:
            trend = 1
    else:
        if close > previous.xu3:
            xu3 = previous.xu1
            xu2 = previous.xu1
            xu1 = previous.xu1
            trend = 1
        elif close < previous.xu:
            xu3 = previous.xu2
            xu2 = previous.xu1
            xu1 = previous.xu
            trend = -1
        else:
            trend = -1

    return LineBreakState(trend=trend, xu=xu, xu1=xu1, xu2=xu2, xu3=xu3)


def position_signal(trend: int, reverse: bool) -> int:
    """Return 1 for long and -1 for short, optionally reversing the source signal."""
    if trend not in (-1, 1):
        raise ValueError("trend must be -1 or 1")
    return -trend if reverse else trend


class ThreeLineBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Three Line Break strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0011


class ThreeLineBreakout(Strategy):
    """Trade the modified three-line-break state from completed daily closes.

    The strategy always targets either long or short exposure. A trend change
    first closes the current position, then opens the opposite side from the
    position-closed event so the source reversal lifecycle is retained.
    """

    def __init__(self, config: ThreeLineBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._state: LineBreakState | None = None
        self._pending_side: OrderSide | None = None
        self._last_close: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self._last_close = close
        self._state = update_line_break_state(close, self._state)
        signal = position_signal(self._state.trend, self.config.reverse)
        desired_side = OrderSide.BUY if signal == 1 else OrderSide.SELL

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit(True)
            return

        if self._has_pending_orders():
            if self._pending_side is not None:
                self._pending_side = desired_side
            return

        if (desired_side == OrderSide.BUY and is_long) or (
            desired_side == OrderSide.SELL and is_short
        ):
            return

        if is_long or is_short:
            self._pending_side = desired_side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        self._enter(desired_side, close)

    def on_position_closed(self, event) -> None:
        """Open the stored opposite side after the close fill, only when flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._pending_side is None:
            return
        side = self._pending_side
        self._pending_side = None
        if self._exit_pending or self._last_close is None or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, self._last_close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
        """
        self._exit_pending = True
        self._pending_side = None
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._state = None
        self._pending_side = None
        self._last_close = None
        self._exit_pending = False
