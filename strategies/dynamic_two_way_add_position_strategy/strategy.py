from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class GavadSignal:
    """Return the current scaled move and the source short-entry decision."""

    scaled_return: float
    enter_short: bool


class GavadSignalModel:
    """Evaluate the two-consecutive-positive-return Pine signal."""

    def __init__(self, signal_threshold: float = 6.0, multiplier: float = 10000.0) -> None:
        if signal_threshold <= 0:
            raise ValueError("signal_threshold must be positive")
        if multiplier <= 0:
            raise ValueError("multiplier must be positive")
        self.signal_threshold = signal_threshold
        self.multiplier = multiplier
        self._previous_close: float | None = None
        self._previous_breakout = False

    def update(self, close: float) -> GavadSignal | None:
        """Append one completed close and return a signal after one prior close exists."""
        if close <= 0:
            raise ValueError("close must be positive")
        if self._previous_close is None:
            self._previous_close = close
            return None
        scaled_return = (close - self._previous_close) / self._previous_close * self.multiplier
        breakout = scaled_return >= self.signal_threshold
        signal = GavadSignal(
            scaled_return=scaled_return,
            enter_short=breakout and self._previous_breakout,
        )
        self._previous_close = close
        self._previous_breakout = breakout
        return signal

    def reset(self) -> None:
        """Restore the model to its pre-data state."""
        self._previous_close = None
        self._previous_breakout = False


def source_date_allows_entry(timestamp: datetime, year: int, month: int, day: int) -> bool:
    """Preserve the Pine component-wise date comparison instead of normal date ordering."""
    return timestamp.year >= year and timestamp.month >= month and timestamp.day >= day


def short_exit_decision(
    entry_price: float,
    high: float,
    low: float,
    price_increment: float,
    profit_ticks: float = 3.0,
    loss_ticks: float = 8.0,
) -> str | None:
    """Return PROFIT, LOSS, or None for the source tick-based short bracket."""
    profit_price = entry_price - profit_ticks * price_increment
    loss_price = entry_price + loss_ticks * price_increment
    profit_touched = low <= profit_price
    loss_touched = high >= loss_price
    if profit_touched and loss_touched:
        return "LOSS"
    if loss_touched:
        return "LOSS"
    if profit_touched:
        return "PROFIT"
    return None


STRATEGY_SLUG = "dynamic-two-way-add-position-strategy"
MIN_LOSS_TICKS = 1.0


class DynamicTwoWayAddPositionStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 433400 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_threshold: PositiveFloat = 6.0
    multiplier: PositiveFloat = 10000.0
    start_year: PositiveInt = 2021
    start_month: PositiveInt = 1
    start_day: PositiveInt = 1
    max_net_profit: PositiveFloat = 150000.0
    profit_ticks: PositiveFloat = 3.0
    loss_ticks: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 36000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.008933
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0108


class DynamicTwoWayAddPositionStrategy(Strategy):
    """Preserve the enabled FMZ short-only GAVAD entry and bracket lifecycle.

    Despite the source name, the enabled code path holds at most one short
    position and never adds to it. Managed runtime contract: the single short
    opening is sized by the shared capital-fraction decision against the Runtime
    exposure snapshot (current equity, gross position, reserved opening orders).
    The source tick bracket is evaluated on completed bars from the actual average
    entry price; any exit (or an open position with no known entry) cancels
    working orders and latches reduce-only closes until actually flat with no
    pending orders. No entry is submitted on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed 0.05 BTC
    replaced by order_fraction), actual-fill bracket and exit latch.
    """

    def __init__(self, config: DynamicTwoWayAddPositionStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.loss_ticks < MIN_LOSS_TICKS:
            raise ValueError("loss_ticks must be at least 1")
        self.instrument: Instrument | None = None
        self.model = GavadSignalModel(config.signal_threshold, config.multiplier)
        self._exit_pending = False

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
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signal = self.model.update(close)
        if not allow_orders or signal is None:
            return

        instrument_id = self.config.instrument_id
        is_short = self.portfolio.is_net_short(instrument_id)
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_short or is_long):
                return
            is_short = is_long = False
        if is_long:
            # The strategy never opens longs; do not hold an unexpected long.
            self._latch_exit(True)
            return
        if is_short:
            entry = self._average_entry_price()
            if entry is None or self._exit_reason(entry, high, low) is not None:
                self._latch_exit(True)
            return

        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if (
            signal.enter_short
            and not self._has_pending_orders()
            and source_date_allows_entry(
                timestamp,
                int(self.config.start_year),
                int(self.config.start_month),
                int(self.config.start_day),
            )
            and self._realized_net_profit() < float(self.config.max_net_profit)
        ):
            self._submit_short_entry(close)

    def _exit_reason(self, entry: float, high: float, low: float) -> str | None:
        return short_exit_decision(
            entry,
            high,
            low,
            self.instrument.price_increment.as_double(),
            float(self.config.profit_ticks),
            float(self.config.loss_ticks),
        )

    def _average_entry_price(self) -> float | None:
        """Actual average fill of the open short; None when no strategy position is known."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel working orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _realized_net_profit(self) -> float:
        """Return realized instrument PnL using zero before any closed position exists."""
        realized = self.portfolio.realized_pnl(self.config.instrument_id)
        return 0.0 if realized is None else realized.as_double()

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_short_entry(self, price: float) -> None:
        """Submit the managed-size market sell for the single short position."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
        self._exit_pending = False
