from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "keltner-channel-stop-flip"


class KeltnerChannelStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Source inputs plus managed sizing and an added percent loss exit.

    The legacy fixed one-unit ``order_quantity`` is replaced by
    ``initial_capital * leverage * order_fraction`` opening notional.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    use_true_range: bool = True
    length: PositiveInt = 20
    multiplier: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6394
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class KeltnerChannelStopFlip(Strategy):
    """Trade persistent stop entries on Keltner channel crossovers.

    The FMZ source places a long stop one tick above the crossover bar high and
    a short stop one tick below the crossover bar low. A pending stop remains
    active until it fills or price returns through the channel midpoint. A new
    crossover replaces the pending stop on the same side. When a position is
    open, the opposite stop is a reduce-only close at the same trigger and the
    managed opening is submitted only after the close leaves the account flat.
    An added ``stop_loss_pct`` stop from the actual average fill latches a
    reduce-only exit until the account is flat with no pending orders.
    """

    def __init__(self, config: KeltnerChannelStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._close_ma = SimpleMovingAverage(int(config.length))
        self._range_ma = SimpleMovingAverage(int(config.length))
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._long_order: Order | None = None
        self._short_order: Order | None = None
        self._exit_pending = False
        self._pending_reversal: OrderSide | None = None
        self._reversal_trigger: float | None = None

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
        state = self._advance(bar)
        self._discard_closed_orders()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        side = self._current_side()
        # Risk exit runs before signal readiness and pending-order management.
        if self._exit_pending or self._stop_breached(high, low, side):
            self._latch_risk_exit(side)
            return
        if state is None:
            return

        mid = state["mid"]
        if self._long_order is not None and (
            close < mid or high >= self._long_order.trigger_price.as_double()
        ):
            self._cancel_pending_long()
        if self._short_order is not None and (
            close > mid or low <= self._short_order.trigger_price.as_double()
        ):
            self._cancel_pending_short()

        if state["cross_upper"]:
            self._cancel_pending_short()
            if not self.portfolio.is_net_long(self.config.instrument_id):
                # Pine strategy.entry with the same id replaces the pending order.
                self._cancel_pending_long()
                self._long_order = self._submit_stop(OrderSide.BUY, high)
        if state["cross_lower"]:
            self._cancel_pending_long()
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._cancel_pending_short()
                self._short_order = self._submit_stop(OrderSide.SELL, low)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal after its reduce-only stop left the account flat."""
        side = self._pending_reversal
        trigger = self._reversal_trigger
        if side is None or trigger is None or self._exit_pending:
            return
        if self._current_side() != 0 or self._has_opening_pending():
            return
        self._pending_reversal = None
        self._reversal_trigger = None
        quantity = self._quantity(trigger)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
            )
        )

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
        """Return whether the completed bar traded through the stop from the actual fill."""
        if side == 0:
            return False
        position = self._open_position()
        if position is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        entry = float(position.avg_px_open)
        pct = float(self.config.stop_loss_pct)
        if side == 1:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self._reversal_trigger = None
        self._long_order = None
        self._short_order = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_any_pending():
            self._exit_pending = False

    def _has_any_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        """Advance channel state and return the current crossover snapshot."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        price_increment = self.instrument.price_increment.as_double() if self.instrument else 0.0
        bar_range = high - low
        if self.config.use_true_range and self._previous_close is not None:
            bar_range = max(
                bar_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )

        previous_close = self._previous_close
        previous_upper = self._previous_upper
        previous_lower = self._previous_lower
        self._close_ma.update_raw(close)
        self._range_ma.update_raw(bar_range)
        self._previous_close = close
        if not self._close_ma.initialized or not self._range_ma.initialized:
            return None

        mid = float(self._close_ma.value)
        range_ma = float(self._range_ma.value)
        upper = mid + range_ma * float(self.config.multiplier)
        lower = mid - range_ma * float(self.config.multiplier)
        self._previous_upper = upper
        self._previous_lower = lower
        cross_upper = (
            previous_close is not None
            and previous_upper is not None
            and close > upper
            and previous_close <= previous_upper
        )
        cross_lower = (
            previous_close is not None
            and previous_lower is not None
            and close < lower
            and previous_close >= previous_lower
        )
        return {
            "mid": mid,
            "upper": upper,
            "lower": lower,
            "cross_upper": cross_upper,
            "cross_lower": cross_lower,
            "long_stop": high + price_increment,
            "short_stop": low - price_increment,
        }

    def _submit_stop(self, side: OrderSide, bar_extreme: float) -> Order | None:
        """Submit a managed opening stop, or a reduce-only reversal close stop."""
        assert self.instrument is not None
        tick = self.instrument.price_increment.as_double()
        trigger = bar_extreme + tick if side == OrderSide.BUY else bar_extreme - tick
        position = self._open_position()
        reversing = position is not None and (
            (side == OrderSide.BUY and position.is_short)
            or (side == OrderSide.SELL and position.is_long)
        )
        try:
            trigger_price = self.instrument.make_price(trigger)
            if reversing:
                quantity = self.instrument.make_qty(position.quantity.as_double(), round_down=True)
            else:
                quantity = None
        except ValueError:
            return None
        if not reversing:
            quantity = self._quantity(trigger)
        if quantity is None or quantity.as_double() <= 0.0:
            return None
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=reversing,
        )
        self.submit_order(order)
        if reversing:
            self._pending_reversal = side
            self._reversal_trigger = trigger
        return order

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

    def _discard_closed_orders(self) -> None:
        if self._long_order is not None and self._long_order.is_closed:
            self._long_order = None
        if self._short_order is not None and self._short_order.is_closed:
            self._short_order = None

    def _cancel_pending_long(self) -> None:
        if self._long_order is not None:
            self.cancel_order(self._long_order)
            self._long_order = None
        if self._pending_reversal == OrderSide.BUY:
            self._pending_reversal = None
            self._reversal_trigger = None

    def _cancel_pending_short(self) -> None:
        if self._short_order is not None:
            self.cancel_order(self._short_order)
            self._short_order = None
        if self._pending_reversal == OrderSide.SELL:
            self._pending_reversal = None
            self._reversal_trigger = None

    def on_stop(self) -> None:
        self._pending_reversal = None
        self._reversal_trigger = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._close_ma.reset()
        self._range_ma.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._long_order = None
        self._short_order = None
        self._exit_pending = False
        self._pending_reversal = None
        self._reversal_trigger = None
