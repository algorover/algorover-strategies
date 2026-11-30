from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "high-5-trading-technique"


def _sma(values: deque[float], period: int) -> float | None:
    """Return the latest simple average, or None until the window is full."""
    if len(values) < period:
        return None
    return sum(list(values)[-period:]) / period


def _entry_signal(
    *,
    close: float,
    sma_slow: float,
    sma_fast: float,
    ema_high: float,
    ema_low: float,
) -> int:
    """Return 1 for long, -1 for short, and 0 when no entry is present."""
    long_setup = (
        close > sma_slow
        and close > sma_fast
        and ema_high > sma_fast
        and sma_fast > sma_slow
    )
    short_setup = (
        close < sma_slow
        and close < sma_fast
        and ema_low < sma_fast
        and sma_fast < sma_slow
    )
    if long_setup and close <= ema_low:
        return 1
    if short_setup and close >= ema_high:
        return -1
    return 0


class High5TradingTechniqueConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma89_length: PositiveInt = 89
    sma21_length: PositiveInt = 21
    ema5_high_length: PositiveInt = 5
    ema5_low_length: PositiveInt = 5
    stop_loss_points: PositiveFloat = 25.0
    take_profit_points: PositiveFloat = 25.0
    warmup_days: PositiveInt = 8
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0372
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0447


class High5TradingTechnique(Strategy):
    """Port of FMZ 474962, the two-leg High 5 moving-average strategy.

    The first leg uses a fixed stop and target. The second leg uses the same
    fixed stop plus a trailing exit that activates after the configured number
    of instrument ticks. The source 2-hour period maps to
    ``2-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: the single opening order (both legs together) is sized
    by the shared capital-fraction decision against the Runtime exposure snapshot;
    ``order_fraction`` replaces the legacy fixed ``2 x contracts`` quantity. A
    one-leg exit reduces half of the actual position reduce-only. The fixed
    ``stop_loss_points`` stop is rebuilt from the cached ``avg_px_open`` (restart-safe);
    a full exit cancels open orders and closes reduce-only through a persistent latch
    until actually flat with nothing pending, with no entry on that path. An opposite
    signal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (fixed 2 ETH → order
    fraction), actual-position partial exits, exit latch and close-then-open flip.
    """

    def __init__(self, config: High5TradingTechniqueConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_points < 0.01:
            raise ValueError("stop_loss_points must be >= 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(int(config.sma89_length), int(config.sma21_length))
        self._closes: deque[float] = deque(maxlen=history_size)
        self._ema_high = ExponentialMovingAverage(int(config.ema5_high_length))
        self._ema_low = ExponentialMovingAverage(int(config.ema5_low_length))
        self._entry_price: float | None = None
        self._position_side = 0
        self._first_leg_open = False
        self._second_leg_open = False
        self._trail_active = False
        self._best_price: float | None = None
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
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        self._sync_position()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if self._position_side != 0:
            self._manage_exits(bar)
            if self._exit_pending or self._has_pending():
                return

        close = bar.close.as_double()
        if signal == 1 and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signal == -1 and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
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

    def _advance(self, bar: Bar) -> int:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._ema_high.update_raw(high)
        self._ema_low.update_raw(low)
        slow = _sma(self._closes, int(self.config.sma89_length))
        fast = _sma(self._closes, int(self.config.sma21_length))
        if slow is None or fast is None or not self._ema_high.initialized or not self._ema_low.initialized:
            return 0
        return _entry_signal(
            close=close,
            sma_slow=slow,
            sma_fast=fast,
            ema_high=float(self._ema_high.value),
            ema_low=float(self._ema_low.value),
        )

    def _sync_position(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        position = positions[0] if positions else None
        if position is None or not position.is_open:
            self._reset_trade_state()
            return
        side = 1 if position.is_long else -1
        if self._entry_price is None or self._position_side != side:
            self._entry_price = float(position.avg_px_open)
            self._position_side = side
            self._first_leg_open = True
            self._second_leg_open = True
            self._trail_active = False
            self._best_price = self._entry_price

    def _manage_exits(self, bar: Bar) -> None:
        if self._entry_price is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        stop_distance = float(self.config.stop_loss_points)
        tick_distance = float(self.config.take_profit_points) * self.instrument.price_increment.as_double()
        target_distance = float(self.config.take_profit_points)

        first_exit = False
        second_exit = False
        if self._position_side == 1:
            fixed_stop = self._entry_price - stop_distance
            first_exit = low <= fixed_stop or high >= self._entry_price + target_distance
            second_exit = low <= fixed_stop
            if not second_exit and high >= self._entry_price + tick_distance:
                self._trail_active = True
                self._best_price = max(self._best_price or high, high)
            if self._trail_active and self._best_price is not None:
                second_exit = low <= self._best_price - tick_distance
        else:
            fixed_stop = self._entry_price + stop_distance
            first_exit = high >= fixed_stop or low <= self._entry_price - target_distance
            second_exit = high >= fixed_stop
            if not second_exit and low <= self._entry_price - tick_distance:
                self._trail_active = True
                self._best_price = min(self._best_price or low, low)
            if self._trail_active and self._best_price is not None:
                second_exit = high >= self._best_price + tick_distance

        exit_count = int(first_exit and self._first_leg_open) + int(
            second_exit and self._second_leg_open
        )
        if exit_count == 0:
            return
        if first_exit:
            self._first_leg_open = False
        if second_exit:
            self._second_leg_open = False
        if exit_count == 2 or not (self._first_leg_open or self._second_leg_open):
            self._latch_exit(True)
            return
        self._submit_reduction()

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

    def _submit_reduction(self) -> None:
        """Close one leg: half of the actual open position, reduce-only."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        side = OrderSide.SELL if self._position_side == 1 else OrderSide.BUY
        half = float(positions[0].quantity) / 2.0
        min_qty = self.instrument.min_quantity
        if min_qty is not None and half < float(min_qty):
            # One leg cannot be split off the actual position: close it all.
            self._latch_exit(True)
            return
        quantity = self.instrument.make_qty(half, round_down=True)
        if float(quantity) <= 0.0:
            self._latch_exit(True)
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reset_trade_state(self) -> None:
        self._entry_price = None
        self._position_side = 0
        self._first_leg_open = False
        self._second_leg_open = False
        self._trail_active = False
        self._best_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema_high.reset()
        self._ema_low.reset()
        self._reset_trade_state()
        self._exit_pending = False
        self._deferred_entry = None
