from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "monthly-open-donchian-cross"


class MonthlyOpenDonchianCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 21
    take_profit_pct: PositiveFloat = 15.0
    partial_exit_fraction: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MonthlyOpenDonchianCross(Strategy):
    """Monthly-open Donchian level cross with partial percent take profit.

    FMZ index 3394 (Channel-Trend-Strategy.md). Pine ``STR-TREND``: ``xdaily``
    is monthly ``open`` via ``request.security(..., "M", ...)``; ``XXX`` toggles
    between Donchian upper/lower of that series; ``crossover(close, XXX)`` long,
    ``crossunder`` short with opposite ``strategy.close``; ``strategy.exit`` takes
    50% at ``XXX * (1 ± take_profit_pct/100)``. Source ``period: 1h``.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the partial
    take-profit and closes use the actual position, reduce-only. A reversal
    closes reduce-only first and opens the new side only in ``on_position_closed``
    once flat with nothing pending. V3 adds a ``stop_loss_pct`` loss exit from the
    actual average entry price (``avg_px_open``, so it survives a restart), checked
    on completed bars; the stop, and a net position without a strategy position
    record, close through a persistent exit latch (cancel orders, keep closing
    reduce-only until flat; no entry meanwhile).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, added percent stop and exit latch.
    """

    def __init__(self, config: MonthlyOpenDonchianCrossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.partial_exit_fraction > 1.0:
            raise ValueError("partial_exit_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._monthly_opens: deque[float] = deque(maxlen=int(config.channel_length))
        self._current_month: tuple[int, int] | None = None
        self._monthly_open: float | None = None
        self._prev_close: float | None = None
        self._prev_xxx: float | None = None
        self._xxx: float | None = None
        self._take_profit_price: float | None = None
        self._partial_taken = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _month_key(self, ts_event: int) -> tuple[int, int]:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        return dt.year, dt.month

    def _advance(self, bar: Bar, *, trade: bool) -> float | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        month_key = self._month_key(bar.ts_event)
        if self._current_month != month_key:
            self._current_month = month_key
            self._monthly_open = open_px
        assert self._monthly_open is not None
        self._monthly_opens.append(self._monthly_open)

        if len(self._monthly_opens) < self.config.channel_length:
            self._prev_close = close
            return None

        lower = min(self._monthly_opens)
        upper = max(self._monthly_opens)
        xxx = lower if close > upper else upper
        prior_close = self._prev_close
        prior_xxx = self._prev_xxx

        buy = (
            prior_close is not None
            and prior_xxx is not None
            and crossed_over(prior_close, prior_xxx, close, xxx)
        )
        sell = (
            prior_close is not None
            and prior_xxx is not None
            and crossed_under(prior_close, prior_xxx, close, xxx)
        )

        self._xxx = xxx
        self._prev_close = close
        self._prev_xxx = xxx

        if not trade or prior_xxx is None:
            return xxx
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return xxx
        if self._has_pending():
            return xxx
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None:
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return xxx
            if self._stop_hit(bar.high.as_double(), bar.low.as_double(), entry, is_long=is_long):
                self._latch_exit(True)
                return xxx

        tp_pct = float(self.config.take_profit_pct) / 100.0

        if is_long and not self._partial_taken and self._take_profit_price is not None:
            if close >= self._take_profit_price:
                self._partial_close()
                self._partial_taken = True

        if is_short and not self._partial_taken and self._take_profit_price is not None:
            if close <= self._take_profit_price:
                self._partial_close()
                self._partial_taken = True

        if buy and not is_long:
            self._open(OrderSide.BUY, close, xxx * (1.0 + tp_pct), close_first=is_short)
        elif sell and not is_short:
            self._open(OrderSide.SELL, close, xxx * (1.0 - tp_pct), close_first=is_long)

        return xxx

    def _partial_close(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        qty = pos.quantity.as_double() * float(self.config.partial_exit_fraction)
        try:
            quantity = self.instrument.make_qty(qty, round_down=True)  # type: ignore[union-attr]
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, take_profit: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._take_profit_price = take_profit
        self._partial_taken = False

    def _open(self, side: OrderSide, price: float, take_profit: float, *, close_first: bool) -> None:
        if close_first:
            # Close the old side first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, price, take_profit)
            self._take_profit_price = None
            self._partial_taken = False
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price, take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._take_profit_price = None
            self._partial_taken = False
        if self._deferred_entry is None:
            return
        side, price, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, take_profit)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._take_profit_price = None
        self._partial_taken = False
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, entry: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self._monthly_opens.clear()
        self._current_month = None
        self._monthly_open = None
        self._prev_close = None
        self._prev_xxx = None
        self._xxx = None
        self._take_profit_price = None
        self._partial_taken = False
        self._exit_pending = False
        self._deferred_entry = None
