from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "keltner-channel-pullback"


class KeltnerChannelPullbackConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Keltner Channel pullback strategy.

    The legacy fixed one-unit ``trade_size`` is replaced by managed sizing:
    ``initial_capital * leverage * order_fraction`` opening notional.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    keltner_length: PositiveInt = 200
    atr_length: PositiveInt = 200
    keltner_deviation: PositiveFloat = 8.0
    close_on_sma_touch: bool = False
    enter_on_border_touch_from_inside: bool = False
    stop_loss_ticks: PositiveInt = 50
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074


class KeltnerChannelPullback(Strategy):
    """Trade pullbacks at an SMA and Wilder ATR Keltner Channel.

    The implementation preserves the Pine v2 source, including its SMA center,
    close-based cross semantics, fixed tick stop, and the unusual long order in
    the optional inside-touch sell branch. Reversals close reduce-only first and
    open only once flat with no pending orders. An open position without a
    tracked stop order (for example after a restart) gets its tick stop rebuilt
    from the actual average fill, and a completed-bar breach of that level
    latches a reduce-only exit until the account is flat.
    """

    def __init__(self, config: KeltnerChannelPullbackConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.stop_loss_ticks < 1:
            raise ValueError("stop_loss_ticks must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=config.keltner_length)
        self._true_ranges: deque[float] = deque(maxlen=config.atr_length)
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._previous_sma: float | None = None
        self._previous_top: float | None = None
        self._previous_bottom: float | None = None
        self._entry_order_ids: set[ClientOrderId] = set()
        self._stop_order_ids: set[ClientOrderId] = set()
        self._exit_pending = False
        self._pending_reversal: OrderSide | None = None
        self._last_close: float | None = None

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
            self._advance(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self._last_close = bar.close.as_double()
        side = self._current_side()
        # Risk exit runs before signal readiness and pending-order checks.
        if self._exit_pending or self._stop_breached(
            bar.high.as_double(), bar.low.as_double(), side,
        ):
            self._latch_risk_exit(side)
            return
        if side != 0:
            self._pending_reversal = None
            self._ensure_stop(side)
        if signals is None or self._has_entry_pending():
            return

        buy_entry, sell_entry, close_buy, close_sell, inside_sell_is_long = signals
        is_long = side == 1
        is_short = side == -1

        # Pine evaluates the buy entry before its optional center-line close.
        if buy_entry and not is_long:
            self._reverse_or_enter(OrderSide.BUY, is_short)
            return
        if close_buy and is_long:
            self._close_position()

        # The source's optional inside-touch SELL entry is explicitly long.
        sell_side = OrderSide.BUY if inside_sell_is_long else OrderSide.SELL
        already_on_side = is_long if sell_side == OrderSide.BUY else is_short
        opposite_side = is_short if sell_side == OrderSide.BUY else is_long
        if sell_entry and not already_on_side:
            self._reverse_or_enter(sell_side, opposite_side)
            return
        if close_sell and is_short:
            self._close_position()

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close left the account flat."""
        side = self._pending_reversal
        if side is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_opening_pending():
            return
        self._pending_reversal = None
        self._submit_entry(side, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _stop_breached(self, high: float, low: float, side: int) -> bool:
        """Return whether the completed bar traded through the tick stop from the actual fill."""
        if side == 0:
            return False
        position = self._open_position()
        if position is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        stop = self._stop_price(
            fill_price=float(position.avg_px_open),
            is_buy=side == 1,
            tick_size=self.instrument.price_increment.as_double(),
        )
        return low <= stop if side == 1 else high >= stop

    def _ensure_stop(self, side: int) -> None:
        """Rebuild the tick stop from the average fill when no tracked stop is open."""
        if self._has_entry_pending():
            return
        for client_order_id in tuple(self._stop_order_ids):
            order = self.cache.order(client_order_id)
            if order is not None and (order.is_open or order.is_inflight):
                return
            self._stop_order_ids.discard(client_order_id)
        position = self._open_position()
        if position is None:
            return
        stop_value = self._stop_price(
            fill_price=float(position.avg_px_open),
            is_buy=side == 1,
            tick_size=self.instrument.price_increment.as_double(),
        )
        self._submit_stop(side == 1, position.quantity, stop_value)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self._stop_order_ids.clear()
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_any_pending():
            self._exit_pending = False

    def _has_opening_pending(self) -> bool:
        """Return whether a non-reduce-only order is open or inflight."""
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) + self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(not order.is_reduce_only for order in orders)

    def _has_any_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _advance(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool, bool, bool, bool] | None:
        """Advance indicators and return entry, exit, and inside-branch flags."""
        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(
                true_range,
                abs(high - previous_close),
                abs(low - previous_close),
            )

        self._closes.append(close)
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.config.atr_length:
                self._atr = sum(self._true_ranges) / self.config.atr_length
        else:
            self._atr = (
                self._atr * (self.config.atr_length - 1) + true_range
            ) / self.config.atr_length

        ready = len(self._closes) == self.config.keltner_length and self._atr is not None
        sma = sum(self._closes) / self.config.keltner_length if ready else None
        top = sma + self._atr * self.config.keltner_deviation if ready else None
        bottom = sma - self._atr * self.config.keltner_deviation if ready else None

        result = None
        if (
            ready
            and previous_close is not None
            and self._previous_sma is not None
            and self._previous_top is not None
            and self._previous_bottom is not None
        ):
            cross_over_bottom = close > bottom and previous_close <= self._previous_bottom
            cross_under_bottom = close < bottom and previous_close >= self._previous_bottom
            cross_under_top = close < top and previous_close >= self._previous_top
            cross_over_sma = close > sma and previous_close <= self._previous_sma
            cross_under_sma = close < sma and previous_close >= self._previous_sma
            inside = self.config.enter_on_border_touch_from_inside
            buy_entry = cross_under_bottom if inside else cross_over_bottom
            sell_entry = cross_over_bottom if inside else cross_under_top
            result = (
                buy_entry,
                sell_entry,
                self.config.close_on_sma_touch and cross_over_sma,
                self.config.close_on_sma_touch and cross_under_sma,
                inside and sell_entry,
            )

        self._previous_close = close
        self._previous_sma = sma
        self._previous_top = top
        self._previous_bottom = bottom
        return result

    def _has_entry_pending(self) -> bool:
        pending = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) + self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(order.client_order_id not in self._stop_order_ids for order in pending)

    def _reverse_or_enter(self, side: OrderSide, has_opposite_position: bool) -> None:
        self._cancel_stops()
        if has_opposite_position:
            # Close-then-open reversal: the opening is sized only once flat.
            self._pending_reversal = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, self._last_close)

    def _submit_entry(self, side: OrderSide, price: float | None) -> None:
        if price is None:
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self._entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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

    def _close_position(self) -> None:
        self._cancel_stops()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.client_order_id in self._stop_order_ids:
            self._stop_order_ids.discard(event.client_order_id)
            return
        if event.client_order_id not in self._entry_order_ids:
            return
        self._entry_order_ids.discard(event.client_order_id)
        if self.instrument is None:
            return

        stop_value = self._stop_price(
            fill_price=event.last_px.as_double(),
            is_buy=event.is_buy,
            tick_size=self.instrument.price_increment.as_double(),
        )
        self._submit_stop(event.is_buy, event.last_qty, stop_value)

    def _submit_stop(self, is_buy: bool, quantity, stop_value: float) -> None:
        """Submit a reduce-only tick stop for an entry fill or the actual position."""
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if is_buy else OrderSide.BUY,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_value),
            reduce_only=True,
        )
        self._stop_order_ids.add(stop_order.client_order_id)
        self.submit_order(stop_order)

    def _stop_price(self, fill_price: float, is_buy: bool, tick_size: float) -> float:
        """Return the fixed-tick stop trigger for one entry fill."""
        distance = self.config.stop_loss_ticks * tick_size
        return fill_price - distance if is_buy else fill_price + distance

    def _cancel_stops(self) -> None:
        for client_order_id in tuple(self._stop_order_ids):
            order = self.cache.order(client_order_id)
            if order is not None and order.is_open:
                self.cancel_order(order)
        self._stop_order_ids.clear()

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._true_ranges.clear()
        self._atr = None
        self._previous_close = None
        self._previous_sma = None
        self._previous_top = None
        self._previous_bottom = None
        self._entry_order_ids.clear()
        self._stop_order_ids.clear()
        self._exit_pending = False
        self._pending_reversal = None
        self._last_close = None
