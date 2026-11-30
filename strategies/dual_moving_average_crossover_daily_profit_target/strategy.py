from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import NonNegativeFloat
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.enums import PositionSide
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> int:
    """Return 1 for a bullish cross, -1 for a bearish cross, or 0."""
    if previous_fast <= previous_slow and fast > slow:
        return 1
    if previous_fast >= previous_slow and fast < slow:
        return -1
    return 0


def combined_stop_price(
    side: PositionSide,
    entry_price: float,
    favorable_price: float,
    stop_loss_amount: float,
    trail_offset_price: float,
) -> float:
    """Return the tighter fixed or immediately active trailing stop."""
    if side == PositionSide.LONG:
        return max(entry_price - stop_loss_amount, favorable_price - trail_offset_price)
    return min(entry_price + stop_loss_amount, favorable_price + trail_offset_price)


STRATEGY_SLUG = "dual-moving-average-crossover-daily-profit-target"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


class DualMovingAverageCrossoverDailyProfitTargetConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration matching the representable FMZ Pine inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    daily_target: NonNegativeFloat = 200.0
    stop_loss_amount: PositiveFloat = 100.0
    trail_offset: PositiveFloat = 20.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


class DualMovingAverageCrossoverDailyProfitTarget(Strategy):
    """Trade SMA crosses with fixed, trailing, and cumulative-profit exits.

    The Pine source labels ``strategy.netprofit`` as a daily target but does not
    reset it by date. This port therefore uses cumulative realized profit. Pine
    defines ``trail_offset`` in ticks, so the configured value is multiplied by
    the instrument price increment before the trailing stop is calculated.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). A reversal closes the
    opposite position reduce-only first and opens only once the account is flat
    with no pending orders (``on_position_closed`` / ``on_order_canceled``).
    The existing reduce-only protective stop (fixed amount or immediately
    active trailing offset from the actual average entry) is the loss exit.

    Restart protection: every live bar, a net position whose protective stop is
    neither tracked open, resting reduce-only nor in flight gets its stop state
    restored from the cached position's ``avg_px_open`` and the stop re-submitted
    with ``stop_loss_amount`` / ``trail_offset``; without a single strategy position
    record, or when that stop is already crossed, the position is closed through a
    reduce-only exit latch that blocks entries until flat with nothing pending.
    """

    def __init__(self, config: DualMovingAverageCrossoverDailyProfitTargetConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._position_side: PositionSide | None = None
        self._entry_price: float | None = None
        self._favorable_price: float | None = None
        self._stop_order = None
        self._realized_profit = 0.0
        self._target_reached = False
        self._pending_reversal: OrderSide | None = None
        self._stopping = False
        self._last_close: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_trailing_stop(bar)
        signal = self._advance(bar.close.as_double(), trade=True)
        self._last_close = bar.close.as_double()
        if self._restart_guard(self._last_close):
            return
        if self._profit_target_reached():
            self._target_reached = True
            self._pending_reversal = None
            self.cancel_all_orders(self.config.instrument_id)
            if not self.portfolio.is_flat(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal == 1:
            self._reverse_or_enter(OrderSide.BUY)
        elif signal == -1:
            self._reverse_or_enter(OrderSide.SELL)

    def on_position_opened(self, event: PositionOpened) -> None:
        """Create one protective stop from the actual average entry price."""
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        self._position_side = event.side
        self._entry_price = float(event.avg_px_open)
        self._favorable_price = self._entry_price
        self._submit_protective_stop(event.quantity, event.position_id)

    def on_position_closed(self, event: PositionClosed) -> None:
        """Accumulate source net profit and complete a queued reversal."""
        if event.instrument_id != self.config.instrument_id:
            return
        self._realized_profit += event.realized_pnl.as_double()
        self.cancel_all_orders(self.config.instrument_id)
        self._clear_position_state()
        if self._stopping or self._profit_target_reached() or self._pending_reversal is None:
            self._pending_reversal = None
            self._target_reached = self._profit_target_reached()
            return
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        """Open a queued reversal only once flat with no open or in-flight orders."""
        side = self._pending_reversal
        if side is None:
            return
        if self._stopping or self._target_reached or self._profit_target_reached():
            self._pending_reversal = None
            return
        if not self._is_flat() or self._has_open_or_inflight():
            return
        self._pending_reversal = None
        self._enter(side)

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost protective stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)) or self._has_pending():
            return False
        if self._stop_order is not None and self._stop_order.is_open:
            return False
        if any(
            order.is_reduce_only and order.order_type in _STOP_ORDER_TYPES
            for order in self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit()
        self._position_side = PositionSide.LONG if is_long else PositionSide.SHORT
        self._entry_price = entry
        self._favorable_price = entry
        stop = self._current_stop_price()
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
            self._clear_position_state()
            return self._latch_exit()
        self._submit_protective_stop(positions[0].quantity, positions[0].id)
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_open_or_inflight():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_open_or_inflight(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self._has_pending()
        )

    def _advance(self, close: float, *, trade: bool) -> int:
        """Update both SMAs and return the source crossover direction."""
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        signal = 0
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and previous_fast is not None
            and previous_slow is not None
        ):
            signal = crossover_signal(
                previous_fast,
                previous_slow,
                float(self._fast.value),
                float(self._slow.value),
            )
        if self._fast.initialized and self._slow.initialized:
            self._previous_fast = float(self._fast.value)
            self._previous_slow = float(self._slow.value)
        return signal

    def _reverse_or_enter(self, side: OrderSide) -> None:
        if self._target_reached or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        same_side = is_long if side == OrderSide.BUY else is_short
        opposite_side = is_short if side == OrderSide.BUY else is_long
        if same_side:
            return
        if opposite_side:
            self._pending_reversal = side
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side)

    def _enter(self, side: OrderSide) -> None:
        if self._last_close is None:
            return
        quantity = self._quantity(self._last_close)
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
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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


    def _submit_protective_stop(self, quantity, position_id) -> None:
        assert self.instrument is not None
        assert self._position_side is not None
        assert self._entry_price is not None
        assert self._favorable_price is not None
        trigger = self.instrument.make_price(self._current_stop_price())
        exit_side = OrderSide.SELL if self._position_side == PositionSide.LONG else OrderSide.BUY
        self._stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=trigger,
            reduce_only=True,
        )
        self.submit_order(self._stop_order, position_id=position_id)

    def _update_trailing_stop(self, bar: Bar) -> None:
        if (
            self.instrument is None
            or self._position_side is None
            or self._favorable_price is None
            or self._stop_order is None
            or not self._stop_order.is_open
        ):
            return
        if self._position_side == PositionSide.LONG:
            self._favorable_price = max(self._favorable_price, bar.high.as_double())
        else:
            self._favorable_price = min(self._favorable_price, bar.low.as_double())
        trigger = self.instrument.make_price(self._current_stop_price())
        if self._stop_order.trigger_price != trigger:
            self.modify_order(self._stop_order, trigger_price=trigger)

    def _current_stop_price(self) -> float:
        assert self.instrument is not None
        assert self._position_side is not None
        assert self._entry_price is not None
        assert self._favorable_price is not None
        trail_price = float(self.config.trail_offset) * self.instrument.price_increment.as_double()
        return combined_stop_price(
            self._position_side,
            self._entry_price,
            self._favorable_price,
            float(self.config.stop_loss_amount),
            trail_price,
        )

    def _profit_target_reached(self) -> bool:
        return self.config.daily_target > 0.0 and self._realized_profit >= self.config.daily_target

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_position_state(self) -> None:
        self._position_side = None
        self._entry_price = None
        self._favorable_price = None
        self._stop_order = None

    def on_stop(self) -> None:
        self._stopping = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._realized_profit = 0.0
        self._target_reached = False
        self._pending_reversal = None
        self._stopping = False
        self._last_close = None
        self._exit_pending = False
        self._clear_position_state()
