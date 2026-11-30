from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-tracking-turtle-trading-strategy"


@dataclass(frozen=True)
class TrackingLevels:
    """The four persistent levels after processing one completed bar."""

    long_1: float | None
    profit_1: float | None
    long_2: float | None
    profit_2: float | None


def confirmed_high(
    values: list[float],
    lookback: int,
    previous: float | None,
) -> float | None:
    """Match Pine's persistent level built from ``high[n] >= highest(high, n)``."""

    if len(values) <= lookback:
        return previous
    candidate = values[-lookback - 1]
    return candidate if candidate >= max(values[-lookback:]) else previous


def confirmed_low(
    values: list[float],
    lookback: int,
    previous: float | None,
) -> float | None:
    """Match Pine's persistent level built from ``low[n] <= lowest(low, n)``."""

    if len(values) <= lookback:
        return previous
    candidate = values[-lookback - 1]
    return candidate if candidate <= min(values[-lookback:]) else previous


class DualTrackingTurtleTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_1: PositiveInt = 55
    profit_1: PositiveInt = 20
    entry_2: PositiveInt = 20
    profit_2: PositiveInt = 10
    stop_1_pct: PositiveFloat = 1.0
    stop_2_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualTrackingTurtleTradingStrategy(Strategy):
    """Long-only dual tracking-level strategy migrated from FMZ 435949.

    A level changes only after its old high or low remains extreme for the full
    lookback. The source submits one of two stop-entry branches while flat. Each
    branch retains its own percent stop and confirmed-low profit stop. Orders
    calculated from a completed bar become eligible on the following bar.

    Strategy Refactor V3: every simulated stop entry is sized through the shared managed
    capital-fraction decision with the Runtime exposure snapshot and is taken only while
    flat with no pending orders. The source branch stops are kept. They arm only after a
    later bar clears the entry level, so an unconditional ``stop_loss_pct`` loss exit from
    the actual average fill was added. Every exit cancels open orders and closes
    reduce-only through a persistent latch until the account is flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: DualTrackingTurtleTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(
            int(config.entry_1),
            int(config.profit_1),
            int(config.entry_2),
            int(config.profit_2),
        ) + 1
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._levels = TrackingLevels(None, None, None, None)
        self._pending_entry: tuple[int, float] | None = None
        self._entry_branch: int | None = None
        self._entry_price: float | None = None
        self._stoploss_1: float | None = None
        self._stoploss_2: float | None = None
        self._active_exit_stop: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)
            self._arm_entry(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        opened = False
        in_position = self._in_position()

        exit_hit = in_position and self._stop_hit(low)
        if (
            in_position
            and self._entry_branch is not None
            and self._active_exit_stop is not None
            and low <= self._active_exit_stop
        ):
            exit_hit = True
        if exit_hit:
            self._clear_position_state()
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                # No entry on the exit path; levels keep tracking completed bars.
                self._advance(bar)
                self._refresh_percent_stops(bar, None)
                self._arm_entry(bar)
                return
            in_position = False

        if not in_position and self._entry_branch is not None and not self._has_pending_orders():
            # The entry never filled (sizing gate, venue reject or expiry): release the branch.
            self._clear_position_state()

        if (
            self._entry_branch is None
            and self._pending_entry is not None
            and not in_position
        ):
            branch, stop_price = self._pending_entry
            if high >= stop_price and not self._has_pending_orders():
                execution_price = max(stop_price, bar.open.as_double())
                if self._enter_long(execution_price):
                    self._entry_branch = branch
                    self._entry_price = execution_price
                    self._active_exit_stop = None
                    opened = True

        self._advance(bar)

        if self._entry_branch is not None:
            self._update_exit_order(bar)
        if self._entry_branch is None and not opened:
            self._refresh_percent_stops(bar, None)
            self._arm_entry(bar)

    def _in_position(self) -> bool:
        return not self.portfolio.is_flat(self.config.instrument_id)

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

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

    def _advance(self, bar: Bar) -> TrackingLevels:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        highs = list(self._highs)
        lows = list(self._lows)
        self._levels = TrackingLevels(
            confirmed_high(highs, int(self.config.entry_1), self._levels.long_1),
            confirmed_low(lows, int(self.config.profit_1), self._levels.profit_1),
            confirmed_high(highs, int(self.config.entry_2), self._levels.long_2),
            confirmed_low(lows, int(self.config.profit_2), self._levels.profit_2),
        )
        return self._levels

    def _arm_entry(self, bar: Bar) -> None:
        long_1 = self._levels.long_1
        long_2 = self._levels.long_2
        if long_1 is None:
            return
        low = bar.low.as_double()
        high = bar.high.as_double()
        if low < long_1 and high < long_1:
            self._pending_entry = (1, long_1)
        elif long_2 is not None and low > long_1 and high < long_2:
            self._pending_entry = (2, long_2)

    def _update_exit_order(self, bar: Bar) -> None:
        branch = self._entry_branch
        entry_price = self._average_entry_price()
        if branch is None or entry_price is None:
            return
        self._refresh_percent_stops(bar, entry_price)
        high = bar.high.as_double()
        long_level = self._levels.long_1 if branch == 1 else self._levels.long_2
        profit_level = self._levels.profit_1 if branch == 1 else self._levels.profit_2
        if long_level is None or profit_level is None:
            return

        percent_stop = self._stoploss_1 if branch == 1 else self._stoploss_2
        if high > long_level and percent_stop is not None:
            self._active_exit_stop = max(percent_stop, profit_level)

    def _refresh_percent_stops(self, bar: Bar, entry_price: float | None) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_1 = self._levels.long_1
        long_2 = self._levels.long_2
        if long_1 is not None and low < long_1 and high > long_1:
            self._stoploss_1 = (
                None
                if entry_price is None
                else entry_price * (1.0 - float(self.config.stop_1_pct) / 100.0)
            )
        if long_2 is not None and low < long_2 and high > long_2:
            self._stoploss_2 = (
                None
                if entry_price is None
                else entry_price * (1.0 - float(self.config.stop_2_pct) / 100.0)
            )

    def _average_entry_price(self) -> float | None:
        if self.cache is None:
            return self._entry_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            return float(positions[0].avg_px_open)
        return self._entry_price

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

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

    def _clear_position_state(self) -> None:
        self._entry_branch = None
        self._entry_price = None
        self._active_exit_stop = None
        self._pending_entry = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._levels = TrackingLevels(None, None, None, None)
        self._clear_position_state()
        self._exit_pending = False
        self._stoploss_1 = None
        self._stoploss_2 = None
