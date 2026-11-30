from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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


STRATEGY_SLUG = "trend-sync-pro-smc"


@dataclass(frozen=True)
class SourceDecision:
    """Return source entry and manual-exit decisions for one closed bar."""

    enter_long: bool = False
    enter_short: bool = False
    exit_long: bool = False
    exit_short: bool = False


class TrendSyncState:
    """Reproduce confirmed Pine pivots and cross signals bar by bar."""

    def __init__(self, trend_period: int) -> None:
        if trend_period <= 0:
            raise ValueError("trend_period must be positive")
        self.trend_period = trend_period
        self._bars: deque[tuple[float, float]] = deque(maxlen=2 * trend_period + 1)
        self._previous_close: float | None = None
        self._previous_htf_close: float | None = None
        self._previous_trend_value: float | None = None
        self.trend_value: float | None = None
        self.trend_direction_up = False

    def update(self, *, high: float, low: float, close: float, htf_close: float) -> SourceDecision:
        """Consume one closed bar and return entries plus trendline exits."""
        self._bars.append((high, low))
        if len(self._bars) == self._bars.maxlen:
            values = tuple(self._bars)
            center = values[self.trend_period]
            left = values[: self.trend_period]
            right = values[self.trend_period + 1 :]
            pivot_high = all(center[0] > item[0] for item in left + right)
            pivot_low = all(center[1] < item[1] for item in left + right)
            if pivot_high:
                self.trend_value = center[0]
                self.trend_direction_up = False
            if pivot_low:
                self.trend_value = center[1]
                self.trend_direction_up = True

        crosses_above = bool(
            self.trend_value is not None
            and self._previous_close is not None
            and self._previous_trend_value is not None
            and self._previous_close <= self._previous_trend_value
            and close > self.trend_value
        )
        crosses_below = bool(
            self.trend_value is not None
            and self._previous_close is not None
            and self._previous_trend_value is not None
            and self._previous_close >= self._previous_trend_value
            and close < self.trend_value
        )
        htf_trend_up = self._previous_htf_close is not None and htf_close > self._previous_htf_close
        htf_trend_down = self._previous_htf_close is not None and htf_close < self._previous_htf_close
        decision = SourceDecision(
            enter_long=crosses_above and htf_trend_up and self.trend_direction_up,
            enter_short=crosses_below and htf_trend_down and not self.trend_direction_up,
            exit_long=crosses_below,
            exit_short=crosses_above,
        )
        self._previous_close = close
        self._previous_htf_close = htf_close
        self._previous_trend_value = self.trend_value
        return decision

    def reset(self) -> None:
        """Clear all source-series history."""
        self.__init__(self.trend_period)


def protective_prices(close: float, stop_loss_pct: float, take_profit_pct: float, side: int) -> tuple[float, float]:
    """Return stop then limit prices anchored to the source signal close."""
    if side not in (-1, 1):
        raise ValueError("side must be -1 or 1")
    stop = close * (1.0 - side * stop_loss_pct / 100.0)
    take = close * (1.0 + side * take_profit_pct / 100.0)
    return stop, take


class TrendSyncProSmcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 489189."""

    instrument_id: InstrumentId
    bar_type: BarType
    trend_period: PositiveInt = 20
    htf_minutes: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.012


class TrendSyncProSmc(Strategy):
    """One-hour confirmed-pivot trend strategy with fixed percentage exits.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    percentage-of-balance ``order_size_pct`` 1 maps to ``leverage x order_fraction``
    0.01). The reduce-only venue stop and target from the signal close are kept. A
    position found on a completed bar without working exit orders (for example after a
    restart) gets both rebuilt from the actual average entry (``avg_px_open``), or is
    closed through the exit latch when the rebuilt stop is already breached or the
    position has no strategy record. The trendline exit cancels orders and latches
    reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: TrendSyncProSmcConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.source = TrendSyncState(config.trend_period)
        self._entry_orders: dict[str, tuple[int, float, float]] = {}
        self._exit_orders: dict[str, object] = {}
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        if self.config.htf_minutes != 60:
            self.log.error("This migration requires the source 60-minute higher timeframe")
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
        close = bar.close.as_double()
        decision = self.source.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            htf_close=close,
        )
        if not allow_orders:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
        elif in_position:
            if (is_long and decision.exit_long) or (is_short and decision.exit_short):
                self._latch_exit(True)
            elif not self._has_pending():
                self._rebuild_exits(is_long=is_long, close=close)
            return
        if self._is_flat() and not self._entry_orders and not self._has_pending():
            if decision.enter_long:
                self._submit_entry(1, close)
            elif decision.enter_short:
                self._submit_entry(-1, close)

    def _submit_entry(self, side: int, close: float) -> None:
        """Submit one managed market entry and retain signal-close protective levels."""
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        stop, take = protective_prices(
            close,
            self.config.stop_loss_pct,
            self.config.take_profit_pct,
            side,
        )
        self._entry_orders[str(order.client_order_id)] = (side, stop, take)
        self.submit_order(order)

    def _rebuild_exits(self, *, is_long: bool, close: float) -> None:
        """Restart path: rebuild the reduce-only stop and target from the actual entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(True)
            return
        side = 1 if is_long else -1
        stop, take = protective_prices(
            entry, self.config.stop_loss_pct, self.config.take_profit_pct, side,
        )
        if (is_long and close * 100.0 <= stop * 100.0) or (not is_long and close * 100.0 >= stop * 100.0):
            self._latch_exit(True)
            return
        self._submit_exits(side, stop, take, float(positions[0].quantity))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._exit_orders.clear()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_order_denied(self, event) -> None:
        self._entry_orders.pop(str(event.client_order_id), None)

    def on_order_rejected(self, event) -> None:
        self._entry_orders.pop(str(event.client_order_id), None)

    def on_order_filled(self, event) -> None:
        client_order_id = str(event.client_order_id)
        entry = self._entry_orders.pop(client_order_id, None)
        if entry is not None:
            side, stop, take = entry
            self._submit_exits(side, stop, take, event.last_qty.as_double())
            return
        if client_order_id in self._exit_orders:
            self._exit_orders.pop(client_order_id, None)
            self._cancel_exit_orders()

    def _submit_exits(self, side: int, stop: float, take: float, fill_quantity: float) -> None:
        """Submit reduce-only stop and limit orders for a filled entry."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(fill_quantity, round_down=True)
            stop_price = self.instrument.make_price(stop)
            take_price = self.instrument.make_price(take)
        except ValueError:
            self.log.warning("Exit parameters violate instrument precision")
            return
        exit_side = OrderSide.SELL if side == 1 else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        take_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=take_price,
            reduce_only=True,
        )
        self._exit_orders[str(stop_order.client_order_id)] = stop_order
        self._exit_orders[str(take_order.client_order_id)] = take_order
        self.submit_order(stop_order)
        self.submit_order(take_order)

    def _cancel_exit_orders(self) -> None:
        for order in tuple(self._exit_orders.values()):
            self.cancel_order(order)
        self._exit_orders.clear()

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.source.reset()
        self._entry_orders.clear()
        self._exit_orders.clear()
        self._exit_pending = False
