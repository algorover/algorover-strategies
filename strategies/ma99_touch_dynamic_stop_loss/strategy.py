from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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

STRATEGY_SLUG = "ma99-touch-dynamic-stop-loss"


@dataclass(frozen=True)
class SignalDecision:
    """Describe one source-compatible position action and the current SMA."""

    action: str | None
    moving_average: float | None


class MA99TouchSignal:
    """Track SMA touch entries and the source two-close dynamic stop."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be positive")
        self.period = period
        self.closes: deque[float] = deque(maxlen=period)
        self.position_side: str | None = None
        self.stop_price: float | None = None
        self.stop_breached_on_previous_bar = False

    def reset_position(self) -> None:
        """Clear lifecycle state while retaining the warmed SMA window."""
        self.position_side = None
        self.stop_price = None
        self.stop_breached_on_previous_bar = False

    def update(self, *, high: float, low: float, close: float) -> SignalDecision:
        """Return LONG, SHORT, or CLOSE after applying the source rule order."""
        self.closes.append(close)
        if len(self.closes) < self.period:
            return SignalDecision(None, None)

        moving_average = sum(self.closes) / self.period
        touched = low <= moving_average <= high

        # Pine evaluates entries before its stop blocks on every completed bar.
        if touched and close > moving_average:
            self.position_side = "LONG"
            self.stop_price = moving_average
            self.stop_breached_on_previous_bar = False
            action = "LONG"
        elif touched and close < moving_average:
            self.position_side = "SHORT"
            self.stop_price = moving_average
            self.stop_breached_on_previous_bar = False
            action = "SHORT"
        else:
            action = None

        breached = False
        if self.position_side == "LONG" and self.stop_price is not None:
            breached = close < self.stop_price
        elif self.position_side == "SHORT" and self.stop_price is not None:
            breached = close > self.stop_price

        if breached and self.stop_breached_on_previous_bar:
            self.position_side = None
            self.stop_price = None
            self.stop_breached_on_previous_bar = False
            return SignalDecision("CLOSE", moving_average)

        self.stop_breached_on_previous_bar = breached
        return SignalDecision(action, moving_average)


class MA99TouchDynamicStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 449843 execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 99
    warmup_days: PositiveInt = 151
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class MA99TouchDynamicStopLoss(Strategy):
    """Trade daily SMA touches and exit after two closes beyond the entry SMA.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (the source 10% of balance maps to
    ``order_fraction`` 0.1 at leverage 1). The source net reversal (one order of twice
    the target) is replaced by a reduce-only close first; the new entry is deferred until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    two-close stop at the entry SMA is kept. An open position without signal state (for
    example after a restart, since historical bars only warm the SMA) is closed. Every
    exit latches: cancel open orders and keep closing reduce-only until actually flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    missing-state exit and exit latch.
    """

    def __init__(self, config: MA99TouchDynamicStopLossConfig) -> None:
        super().__init__(config)
        expected = BarType.from_str(f"{config.instrument_id}-1-DAY-LAST-EXTERNAL")
        if config.bar_type.spec.timedelta != expected.spec.timedelta:
            raise ValueError("input bar interval must be one day")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal = MA99TouchSignal(config.ma_period)
        self.received_live_bar = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            if not self.received_live_bar:
                # Historical bars warm only the indicator, not a synthetic position.
                self.signal.reset_position()
                self.received_live_bar = True
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        decision = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Two-close stop, or an open position without signal state (unprotected).
        exit_now = in_position and (
            decision.action == "CLOSE" or self.signal.position_side is None
        )
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if decision.action not in ("LONG", "SHORT") or self._has_pending_orders():
            return
        if decision.action == "LONG" and not is_long:
            self._stage(OrderSide.BUY, bar.close.as_double(), opposite_open=is_short)
        elif decision.action == "SHORT" and not is_short:
            self._stage(OrderSide.SELL, bar.close.as_double(), opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already has an unresolved order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    _has_pending = _has_pending_orders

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal = MA99TouchSignal(self.config.ma_period)
        self.received_live_bar = False
        self._exit_pending = False
        self._deferred_entry = None
