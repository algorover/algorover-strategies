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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-stop-loss-trail"


def _entry_signal(
    high: float,
    low: float,
    close: float,
    buy_line: float,
    stop_loss_line: float,
    position_average_price: float | None,
) -> OrderSide | None:
    """Return the final Pine entry direction for one completed bar.

    Pine evaluates the long statement first and the short statement second.
    Therefore, the short direction takes precedence when both statements are
    true and the existing long position is profitable at the current close.
    """
    direction = OrderSide.BUY if high > buy_line else None
    if (
        low < stop_loss_line
        and position_average_price is not None
        and position_average_price < close
    ):
        direction = OrderSide.SELL
    return direction


def _within_entry_window(bar_timestamp_ns: int, now_timestamp_ns: int, days_back: int) -> bool:
    """Return whether a bar is inside Pine's inclusive rolling date window."""
    window_ns = days_back * 86_400_000_000_000
    return now_timestamp_ns - window_ns <= bar_timestamp_ns <= now_timestamp_ns


class DynamicStopLossTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    days_back: PositiveInt = 120
    atr_length: PositiveInt = 14
    sell_coeff: PositiveFloat = 1.5
    buy_coeff: PositiveFloat = 1.2
    max_entries: PositiveInt = 5
    warmup_days: PositiveInt = 15
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.20
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicStopLossTrailStrategy(Strategy):
    """ATR breakout strategy migrated from FMZ strategy 432794.

    Signals use the completed bar's high and low against lines derived from
    the previous close and previous Wilder ATR. Repeated long signals add up
    to five entries, while a profitable long can reverse to short after the
    low crosses the previous stop-loss line.

    Every opening order (first entry and each pyramid add) goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot, so filled adds count
    against the cap; ``order_fraction * max_entries`` must fit the exposure envelope.
    Reversals close the open position reduce-only first and open the new side only in
    ``on_position_closed`` once flat with no pending orders. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed per-add sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicStopLossTrailConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction * max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_close: float | None = None
        self._tr_seed: deque[float] = deque(maxlen=int(config.atr_length))
        self._atr: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_count = 0
        self._average_entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        levels = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if levels is None or self._has_pending():
            return
        now_timestamp_ns = int(self.clock.utc_now().timestamp() * 1_000_000_000)
        if not _within_entry_window(bar.ts_event, now_timestamp_ns, int(self.config.days_back)):
            return
        close = bar.close.as_double()
        buy_line, stop_loss_line = levels
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._reset_position_state()
        elif is_long and self._entry_side != OrderSide.BUY:
            self._entry_side = OrderSide.BUY
            self._entry_count = max(self._entry_count, 1)
        elif is_short and self._entry_side != OrderSide.SELL:
            self._entry_side = OrderSide.SELL
            self._entry_count = max(self._entry_count, 1)

        direction = _entry_signal(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            buy_line=buy_line,
            stop_loss_line=stop_loss_line,
            position_average_price=self._average_entry_price if is_long else None,
        )
        if direction is None:
            return
        if direction == OrderSide.BUY:
            if is_short:
                self._reverse(OrderSide.BUY, close)
                return
            if is_long and self._entry_count >= int(self.config.max_entries):
                return
            self._submit_entry(OrderSide.BUY, close)
            return
        if not is_long:
            return
        self._reverse(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_position_state()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(side, price)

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
        if self._has_pending():
            return True
        self._exit_pending = False
        self._reset_position_state()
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[float, float] | None:
        """Advance Wilder ATR and return prior-bar buy and stop lines."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous_close = self._previous_close
        previous_atr = self._atr
        levels = None
        if previous_close is not None and previous_atr is not None:
            levels = (
                previous_close + previous_atr * float(self.config.buy_coeff),
                previous_close - previous_atr * float(self.config.sell_coeff),
            )
        true_range = high - low if previous_close is None else max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close),
        )
        self._update_atr(true_range)
        self._previous_close = close
        return levels

    def _update_atr(self, true_range: float) -> None:
        length = int(self.config.atr_length)
        if self._atr is None:
            self._tr_seed.append(true_range)
            if len(self._tr_seed) == length:
                self._atr = sum(self._tr_seed) / length
            return
        self._atr = (self._atr * (length - 1) + true_range) / length

    def _submit_entry(self, side: OrderSide, price: float) -> None:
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
        previous_count = self._entry_count if self._entry_side == side else 0
        previous_average = self._average_entry_price if self._entry_side == side else None
        self._entry_side = side
        self._entry_count = previous_count + 1
        if previous_average is None:
            self._average_entry_price = price
        else:
            self._average_entry_price = (
                previous_average * previous_count + price
            ) / self._entry_count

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reset_position_state(self) -> None:
        self._entry_side = None
        self._entry_count = 0
        self._average_entry_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._previous_close = None
        self._tr_seed.clear()
        self._atr = None
        self._reset_position_state()
        self._exit_pending = False
        self._deferred_entry = None
