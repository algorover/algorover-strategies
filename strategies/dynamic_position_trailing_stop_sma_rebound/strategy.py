from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
from datetime import time
from datetime import timedelta
from zoneinfo import ZoneInfo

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
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


NEW_YORK = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
SOURCE_START = datetime(2024, 1, 1, tzinfo=UTC)
STRATEGY_SLUG = "dynamic-position-trailing-stop-sma-rebound"


@dataclass(frozen=True)
class PositionSnapshot:
    """Normalized return structure for one open net position."""

    is_long: bool
    entry_price: float
    quantity: float


def sma_rebound_signal(
    *,
    previous_close: float | None,
    close: float,
    previous_fast_sma: float | None,
    fast_sma: float | None,
    slow_sma: float | None,
) -> tuple[bool, bool]:
    """Return ``(long_signal, short_signal)`` using the source inequalities."""
    if previous_close is None or previous_fast_sma is None or fast_sma is None or slow_sma is None:
        return False, False
    long_signal = previous_close < previous_fast_sma and close > fast_sma and fast_sma > slow_sma
    short_signal = previous_close > previous_fast_sma and close < fast_sma and fast_sma < slow_sma
    return long_signal, short_signal


def is_trading_session(bar_open: datetime) -> bool:
    """Return whether a bar opens inside either source-local trading session."""
    ny_time = bar_open.astimezone(NEW_YORK).time().replace(tzinfo=None)
    london_time = bar_open.astimezone(LONDON).time().replace(tzinfo=None)
    in_new_york = time(9, 45) <= ny_time < time(16, 0)
    in_london = time(8, 15) <= london_time < time(16, 0)
    return in_new_york or in_london


def dynamic_trade_size(
    *,
    equity: float,
    initial_capital: float,
    profit_threshold: float,
    base_size: float,
    increased_size: float,
) -> float:
    """Return the source lot size, preserving the strict profit threshold."""
    return increased_size if equity - initial_capital > profit_threshold else base_size


def trade_size_multiplier(
    *,
    strategy_pnl: float,
    profit_threshold: float,
    base_size: float,
    increased_size: float,
) -> float:
    """Source lot step as a multiplier of the increased size, bounded at 1."""
    size = dynamic_trade_size(
        equity=strategy_pnl,
        initial_capital=0.0,
        profit_threshold=profit_threshold,
        base_size=base_size,
        increased_size=increased_size,
    )
    return min(1.0, size / max(base_size, increased_size))


def update_step_trailing_stop(
    *,
    is_long: bool,
    floating_profit_ticks: float,
    initial_stop: float,
    previous_stop: float,
    tick_size: float,
) -> float:
    """Return the exact sparse Pine trailing-stop step for a closed bar."""
    offset_ticks: float | None = None
    if 20.0 <= floating_profit_ticks < 30.0:
        offset_ticks = 5.0
    elif 31.0 <= floating_profit_ticks < 40.0:
        offset_ticks = 10.0
    elif 41.0 <= floating_profit_ticks < 50.0:
        offset_ticks = 15.0
    if offset_ticks is None:
        return previous_stop
    candidate = initial_stop + offset_ticks * tick_size if is_long else initial_stop - offset_ticks * tick_size
    return max(previous_stop, candidate) if is_long else min(previous_stop, candidate)


def protective_prices(
    *,
    is_long: bool,
    entry_price: float,
    trailing_stop: float,
    risk_multiple: float,
) -> tuple[float, float]:
    """Return ``(stop_price, take_profit_price)`` from the current stop risk."""
    if is_long:
        risk = entry_price - trailing_stop
        return trailing_stop, entry_price + risk_multiple * risk
    risk = trailing_stop - entry_price
    return trailing_stop, entry_price - risk_multiple * risk


class DynamicPositionTrailingStopSmaReboundConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration for FMZ strategy 483109."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_period: PositiveInt = 50
    slow_sma_period: PositiveInt = 200
    initial_capital: PositiveFloat = 50000.0
    equity_profit_threshold: PositiveFloat = 4000.0
    base_trade_size: PositiveFloat = 2.0
    increased_trade_size: PositiveFloat = 3.0
    take_profit_risk_multiple: PositiveFloat = 2.5
    warmup_days: PositiveInt = 10
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1116105
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.134


class DynamicPositionTrailingStopSmaRebound(Strategy):
    """Trade session-filtered SMA rebounds with source-equivalent risk steps.

    Managed runtime (Strategy Refactor V3): the legacy fixed 2 / 3 ETH lots map to
    ``order_fraction`` (the 3 ETH lot at the median ETHUSDT close over
    initial_capital x leverage) times the bounded ``strategy_size_multiplier``
    base / increased (2/3) until this instrument's realized plus unrealized PnL
    exceeds ``equity_profit_threshold``, then 1. Sizing goes through the shared
    ``capital_fraction_decision`` with the Runtime exposure snapshot; no account
    balance is read. A reversal closes reduce-only first and opens the new side
    only from ``on_position_closed`` once flat with no pending opening orders.

    Restart protection (2026-09-26): the stop is the entry signal bar's low/high, which
    has no preset distance from the fill. Every live bar, a net position without its
    in-memory stop, or without a single strategy position record, is closed through a
    reduce-only exit latch that blocks entries until flat with nothing pending. If the
    stop is still tracked but no reduce-only stop is resting or in flight, the tracked
    stop and target are re-submitted, or the position is latch-closed when the close
    has already crossed that stop.
    """

    def __init__(self, config: DynamicPositionTrailingStopSmaReboundConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.base_trade_size > config.increased_trade_size:
            raise ValueError("base_trade_size must not exceed increased_trade_size")
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_closes: deque[float] = deque(maxlen=int(config.fast_sma_period))
        self._slow_closes: deque[float] = deque(maxlen=int(config.slow_sma_period))
        self._previous_close: float | None = None
        self._previous_fast_sma: float | None = None
        self._pending_initial_stop: float | None = None
        self._initial_stop: float | None = None
        self._trailing_stop: float | None = None
        self._active_exit_prices: tuple[float, float] | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._update_signal(bar)
        self._deferred_entry = None
        if self._restart_guard(bar.close.as_double()):
            return
        snapshot = self._position_snapshot()
        if snapshot is None:
            self._reset_position_management(clear_pending=False)
            if self._has_pending_orders():
                return
            if not self._entry_allowed(bar):
                self._pending_initial_stop = None
                return
            if long_signal:
                self._submit_entry(OrderSide.BUY, bar.low.as_double(), bar.close.as_double())
            elif short_signal:
                self._submit_entry(OrderSide.SELL, bar.high.as_double(), bar.close.as_double())
            return

        self._initialize_position_stop()
        if (snapshot.is_long and short_signal) or (not snapshot.is_long and long_signal):
            if self._entry_allowed(bar):
                initial_stop = bar.high.as_double() if snapshot.is_long else bar.low.as_double()
                # Close the old side first; open only once actually flat.
                self._deferred_entry = (
                    OrderSide.SELL if snapshot.is_long else OrderSide.BUY,
                    initial_stop,
                    bar.close.as_double(),
                )
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_position_management(clear_pending=True)
            return
        self._replace_protective_orders(snapshot, bar.close.as_double())

    def _restart_guard(self, close: float) -> bool:
        """Latch-close a position whose stop state was lost across a restart.

        Returns True while the exit latch runs. Orders pending acceptance count as present,
        so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        self._initialize_position_stop()
        if len(positions) != 1 or positions[0].is_long != is_long or self._initial_stop is None:
            return self._latch_exit()
        if self._active_exit_prices is None:
            return False
        if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return False
        if not any(
            order.is_reduce_only
            and order.order_type in (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)
            for order in self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        ):
            # The tracked stop is no longer resting (e.g. it filled short of a dust
            # remainder): close if its level is already crossed, else re-submit it.
            assert self._trailing_stop is not None
            if close <= self._trailing_stop if is_long else close >= self._trailing_stop:
                return self._latch_exit()
            self._active_exit_prices = None
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self._reset_position_management(clear_pending=True)
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _update_signal(self, bar: Bar) -> tuple[bool, bool]:
        """Update both rolling SMAs and return ``(long_signal, short_signal)``."""
        close = bar.close.as_double()
        self._fast_closes.append(close)
        self._slow_closes.append(close)
        fast_sma = (
            sum(self._fast_closes) / len(self._fast_closes)
            if len(self._fast_closes) == self._fast_closes.maxlen
            else None
        )
        slow_sma = (
            sum(self._slow_closes) / len(self._slow_closes)
            if len(self._slow_closes) == self._slow_closes.maxlen
            else None
        )
        signal = sma_rebound_signal(
            previous_close=self._previous_close,
            close=close,
            previous_fast_sma=self._previous_fast_sma,
            fast_sma=fast_sma,
            slow_sma=slow_sma,
        )
        self._previous_close = close
        self._previous_fast_sma = fast_sma
        return signal

    def _entry_allowed(self, bar: Bar) -> bool:
        # External hourly bars are timestamped at close; Pine sessions use bar-open time.
        bar_open = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC) - timedelta(hours=1)
        return bar_open >= SOURCE_START and is_trading_session(bar_open)

    def _position_snapshot(self) -> PositionSnapshot | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        position = positions[0]
        return PositionSnapshot(
            is_long=position.is_long,
            entry_price=float(position.avg_px_open),
            quantity=position.quantity.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending_opening_orders(self) -> bool:
        orders = list(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        ) + list(
            self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )
        return any(not getattr(order, "is_reduce_only", False) for order in orders)

    def _strategy_pnl(self) -> float:
        """Realized plus unrealized PnL of this instrument (no account balance read)."""
        total = 0.0
        for value in (
            self.portfolio.realized_pnl(self.config.instrument_id),
            self.portfolio.unrealized_pnl(self.config.instrument_id),
        ):
            if value is not None:
                total += value.as_double()
        return total

    def _submit_entry(self, side: OrderSide, initial_stop: float, price: float) -> None:
        assert self.instrument is not None
        multiplier = trade_size_multiplier(
            strategy_pnl=self._strategy_pnl(),
            profit_threshold=float(self.config.equity_profit_threshold),
            base_size=float(self.config.base_trade_size),
            increased_size=float(self.config.increased_trade_size),
        )
        quantity = self._qty(price, multiplier)
        if quantity is None:
            return
        self._pending_initial_stop = initial_stop
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _initialize_position_stop(self) -> None:
        if self._initial_stop is None and self._pending_initial_stop is not None:
            self._initial_stop = self._pending_initial_stop
            self._trailing_stop = self._pending_initial_stop
            self._pending_initial_stop = None

    def _replace_protective_orders(self, snapshot: PositionSnapshot, close: float) -> None:
        assert self.instrument is not None
        if self._initial_stop is None or self._trailing_stop is None:
            return
        tick_size = self.instrument.price_increment.as_double()
        floating_ticks = (
            (close - snapshot.entry_price) / tick_size
            if snapshot.is_long
            else (snapshot.entry_price - close) / tick_size
        )
        self._trailing_stop = update_step_trailing_stop(
            is_long=snapshot.is_long,
            floating_profit_ticks=floating_ticks,
            initial_stop=self._initial_stop,
            previous_stop=self._trailing_stop,
            tick_size=tick_size,
        )
        exit_prices = protective_prices(
            is_long=snapshot.is_long,
            entry_price=snapshot.entry_price,
            trailing_stop=self._trailing_stop,
            risk_multiple=float(self.config.take_profit_risk_multiple),
        )
        if exit_prices == self._active_exit_prices:
            return
        self.cancel_all_orders(self.config.instrument_id)
        try:
            stop_price = self.instrument.make_price(exit_prices[0])
            take_profit_price = self.instrument.make_price(exit_prices[1])
            quantity = self.instrument.make_qty(snapshot.quantity, round_down=True)
        except ValueError:
            return
        exit_side = OrderSide.SELL if snapshot.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                trigger_price=stop_price,
                reduce_only=True,
            )
        )
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                price=take_profit_price,
                reduce_only=True,
            )
        )
        self._active_exit_prices = exit_prices

    def _reset_position_management(self, *, clear_pending: bool = True) -> None:
        self._initial_stop = None
        self._trailing_stop = None
        self._active_exit_prices = None
        if clear_pending:
            self._pending_initial_stop = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._reset_position_management()
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None or self.cache.positions_open(instrument_id=self.config.instrument_id):
            return
        if self._has_pending_opening_orders():
            return
        side, initial_stop, price = deferred
        self._submit_entry(side, initial_stop, price)

    def on_position_opened(self, event) -> None:
        # Pine recalculates after an entry fill, so protection starts without waiting for another bar.
        snapshot = self._position_snapshot()
        if snapshot is None:
            return
        self._initialize_position_stop()
        self._replace_protective_orders(snapshot, snapshot.entry_price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._deferred_entry = None
        self._fast_closes.clear()
        self._slow_closes.clear()
        self._previous_close = None
        self._previous_fast_sma = None
        self._exit_pending = False
        self._reset_position_management()
