from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-supply-demand-midline-reversal"


class DynamicSupplyDemandMidlineReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 50
    midline_length: PositiveInt = 20
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DynamicSupplyDemandMidlineReversal(Strategy):
    """Trade candle reversals around the midpoint of a rolling price range.

    The rolling high and low include the current bar, matching Pine Script's
    ``ta.highest`` and ``ta.lowest`` behavior. Exit levels are frozen when a
    signal occurs and remain unchanged for the resulting position.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A signal while a position is open closes it reduce-only
    first; the new entry (with its frozen levels) opens only in ``on_position_closed`` once
    the account is flat with no pending orders. The frozen demand (long) / supply (short)
    level is the loss exit; exits latch (cancel open orders, keep closing reduce-only) until
    flat with nothing pending. A net position without frozen levels is closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open re-entry and
    exit latch.
    """

    def __init__(self, config: DynamicSupplyDemandMidlineReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.midline_length))
        self._highs: deque[float] = deque(maxlen=int(config.length))
        self._lows: deque[float] = deque(maxlen=int(config.length))
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._entry_supply: float | None = None
        self._entry_demand: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred re-entry belongs to the bar that produced it only.
        self._deferred_entry = None
        had_pending_orders = self._has_pending_orders()
        exiting = self._apply_frozen_exits(bar)
        long_signal, short_signal, supply, demand = self._advance(bar)
        if exiting or not (long_signal or short_signal) or had_pending_orders:
            return

        side = OrderSide.BUY if long_signal else OrderSide.SELL
        close = bar.close.as_double()
        # Pine closes every existing trade before submitting the new signal. Close
        # reduce-only first and open only once actually flat with nothing pending.
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        ):
            self._deferred_entry = (side, close, supply, demand)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        self._open(side, close, supply, demand)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, supply, demand = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._open(side, price, supply, demand)

    def _open(self, side: OrderSide, price: float, supply: float, demand: float) -> None:
        self._entry_supply = supply
        self._entry_demand = demand
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool, bool, float | None, float | None]:
        """Advance indicators and return long, short, supply, and demand values."""
        current_open = bar.open.as_double()
        current_close = bar.close.as_double()
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._sma.update_raw(current_close)

        long_signal = False
        short_signal = False
        supply = demand = None
        if len(self._highs) == int(self.config.length) and self._sma.initialized:
            supply = max(self._highs)
            demand = min(self._lows)
            midpoint = (supply + demand) / 2.0
            if self._previous_open is not None and self._previous_close is not None:
                long_signal, short_signal = self.signal_conditions(
                    current_open=current_open,
                    current_close=current_close,
                    previous_open=self._previous_open,
                    previous_close=self._previous_close,
                    sma=float(self._sma.value),
                    midpoint=midpoint,
                )

        self._previous_open = current_open
        self._previous_close = current_close
        return long_signal, short_signal, supply, demand

    @staticmethod
    def signal_conditions(
        *,
        current_open: float,
        current_close: float,
        previous_open: float,
        previous_close: float,
        sma: float,
        midpoint: float,
    ) -> tuple[bool, bool]:
        """Return the source-equivalent ``(long_signal, short_signal)`` pair."""
        long_signal = (
            current_close > sma
            and current_close < midpoint
            and current_close > current_open
            and current_open < previous_close
            and previous_close < previous_open
        )
        short_signal = (
            current_close < sma
            and current_close > midpoint
            and current_close < current_open
            and current_open > previous_close
            and previous_close > previous_open
        )
        return long_signal, short_signal

    def _apply_frozen_exits(self, bar: Bar) -> bool:
        """Apply frozen zone exits; return True while an exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            return self._latch_exit(in_position)
        if not in_position:
            return False
        if self._entry_supply is None or self._entry_demand is None:
            # Net position without frozen levels: exit rather than hold unprotected.
            return self._latch_exit(in_position)
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long and (high >= self._entry_supply or low <= self._entry_demand):
            return self._latch_exit(in_position)
        if is_short and (low <= self._entry_demand or high >= self._entry_supply):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_exit_levels()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def _clear_exit_levels(self) -> None:
        self._entry_supply = None
        self._entry_demand = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._highs.clear()
        self._lows.clear()
        self._previous_open = None
        self._previous_close = None
        self._clear_exit_levels()
        self._exit_pending = False
        self._deferred_entry = None
