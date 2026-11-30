from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "k-consecutive-candles-bull-bear"


class KConsecutiveCandlesBullBearConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_count: PositiveInt = 3
    short_count: PositiveInt = 3
    stop_loss_ticks: PositiveInt = 500
    take_profit_ticks: PositiveInt = 500
    trailing_trigger_ticks: PositiveInt = 200
    trailing_pullback_pct: PositiveFloat = 50.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class KConsecutiveCandlesBullBear(Strategy):
    """Trade consecutive close changes with fixed and trailing exits.

    The source uses one-hour bars. A long signal follows three rising closes and
    a short signal follows three falling closes. Equal closes reset both counts.
    Fixed exits and the trailing activation distance are expressed in instrument
    price ticks.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy fixed ``trade_size`` is
    mapped to ``order_fraction``); one netting position. An opposite signal closes
    the open position reduce-only first and defers the new side until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    tick stop from the actual average entry now latches (cancel open orders, keep
    closing reduce-only) until flat with nothing pending; no entry on that path. A
    net position without a strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal and stop exit latch.
    """

    def __init__(self, config: KConsecutiveCandlesBullBearConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_ticks < 1:
            raise ValueError("stop_loss_ticks must be at least 1")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        if config.trailing_pullback_pct > 100.0:
            raise ValueError("trailing_pullback_pct must be <= 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_close: float | None = None
        self._long_count = 0
        self._short_count = 0
        self._position_side = 0
        self._entry_price: float | None = None
        self._extreme_price: float | None = None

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
            self._update_counts(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        long_signal, short_signal = self._update_counts(close)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side, entry_price = self._open_position()
        self._synchronize_position(side, entry_price, bar)
        in_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)

        # A net position without a strategy position record (e.g. restart) is exited.
        if self._exit_pending or (in_position and side == 0):
            if self._latch_exit(in_position):
                return
            side = 0
        elif side != 0 and entry_price is not None:
            exit_reason = self._exit_reason(
                side=side,
                entry_price=entry_price,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=close,
            )
            if exit_reason is not None and not self._has_pending():
                self.log.info(f"Closing position: {exit_reason}")
                if exit_reason == "stop_loss":
                    self._latch_exit(True)
                    return
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if self._has_pending():
            return
        if long_signal:
            self._reverse_and_enter(OrderSide.BUY, close, side)
        elif short_signal:
            self._reverse_and_enter(OrderSide.SELL, close, side)

    def _update_counts(self, close: float) -> tuple[bool, bool]:
        """Update consecutive counts and return the long and short signals."""
        if self._previous_close is None:
            self._previous_close = close
            return False, False
        if close > self._previous_close:
            self._long_count += 1
            self._short_count = 0
        elif close < self._previous_close:
            self._short_count += 1
            self._long_count = 0
        else:
            self._long_count = 0
            self._short_count = 0
        self._previous_close = close
        return (
            self._long_count >= self.config.long_count,
            self._short_count >= self.config.short_count,
        )

    def _open_position(self) -> tuple[int, float | None]:
        """Return current direction and average entry price as ``(side, price)``."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0, None
        position = positions[0]
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1, float(position.avg_px_open)
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1, float(position.avg_px_open)
        return 0, None

    def _synchronize_position(self, side: int, entry_price: float | None, bar: Bar) -> None:
        """Reset or initialize the favorable extreme after a position transition."""
        if side == 0 or entry_price is None:
            self._position_side = 0
            self._entry_price = None
            self._extreme_price = None
            return
        if side != self._position_side or entry_price != self._entry_price:
            self._position_side = side
            self._entry_price = entry_price
            self._extreme_price = (
                bar.high.as_double() if side > 0 else bar.low.as_double()
            )

    def _exit_reason(
        self,
        side: int,
        entry_price: float,
        high: float,
        low: float,
        close: float,
    ) -> str | None:
        """Return the first active exit reason for the completed bar, if any."""
        assert self.instrument is not None
        tick = self.instrument.price_increment.as_double()
        stop_distance = self.config.stop_loss_ticks * tick
        profit_distance = self.config.take_profit_ticks * tick
        trigger_distance = self.config.trailing_trigger_ticks * tick
        pullback = self.config.trailing_pullback_pct * 0.01

        if side > 0:
            if low <= entry_price - stop_distance:
                return "stop_loss"
            if high >= entry_price + profit_distance:
                return "take_profit"
            extreme = max(high, self._extreme_price or high)
            self._extreme_price = extreme
            trailing_exit = extreme - pullback * (extreme - entry_price)
            if extreme > entry_price + trigger_distance and close < trailing_exit:
                return "trailing_exit"
        else:
            if high >= entry_price + stop_distance:
                return "stop_loss"
            if low <= entry_price - profit_distance:
                return "take_profit"
            extreme = min(low, self._extreme_price or low)
            self._extreme_price = extreme
            trailing_exit = extreme - pullback * (extreme - entry_price)
            if extreme < entry_price - trigger_distance and close > trailing_exit:
                return "trailing_exit"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reverse_and_enter(self, side: OrderSide, price: float, position_side: int) -> None:
        desired_side = 1 if side == OrderSide.BUY else -1
        if position_side == desired_side:
            return
        if position_side != 0:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def _qty(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._previous_close = None
        self._long_count = 0
        self._short_count = 0
        self._position_side = 0
        self._entry_price = None
        self._extreme_price = None
