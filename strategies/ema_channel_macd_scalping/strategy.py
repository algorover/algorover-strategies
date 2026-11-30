from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-channel-macd-scalping"


class _Macd:
    """Compute a Pine-compatible MACD histogram from bar closes."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> float:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return 0.0
        line = self.fast.value - self.slow.value
        self.signal.update_raw(line)
        if not self.signal.initialized:
            return 0.0
        return line - self.signal.value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()


def _signal_sequence(
    *,
    close: float,
    ema_fast: float,
    ema_slow: float,
    previous_ema_fast: float,
    previous_ema_slow: float,
    macd_histogram: float,
) -> tuple[OrderSide, ...]:
    """Return source actions in their original statement order.

    The Pine source evaluates crossover entries before its unconditional
    close-versus-EMA re-entry statements. Preserving the sequence matters on
    the rare bar where a crossover points against the close-based action.
    """

    actions: list[OrderSide] = []
    crossed_up = previous_ema_fast <= previous_ema_slow and ema_fast > ema_slow
    crossed_down = previous_ema_fast >= previous_ema_slow and ema_fast < ema_slow
    if crossed_up and macd_histogram > 0.0:
        actions.append(OrderSide.BUY)
    if close > ema_slow:
        actions.append(OrderSide.BUY)
    if crossed_down and macd_histogram < 0.0:
        actions.append(OrderSide.SELL)
    if close < ema_slow:
        actions.append(OrderSide.SELL)
    return tuple(actions)


class EmaChannelMacdScalpingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 5
    ema_slow_period: PositiveInt = 21
    macd_fast_period: PositiveInt = 18
    macd_slow_period: PositiveInt = 34
    macd_signal_period: PositiveInt = 12
    stop_loss_distance: PositiveFloat = 8.0
    take_profit_distance: PositiveFloat = 15.0
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00077


class EmaChannelMacdScalping(Strategy):
    """Trade the hourly EMA channel with MACD crossover confirmation.

    This is a bar-based port of FMZ strategy 439742. It retains the source's
    5/21 EMA channel, 18/34/12 MACD histogram, repeated close-versus-EMA
    re-entry actions, and absolute 8/15 price brackets (re-anchored to the close on
    every same-side action, as in the source).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the fixed one-unit size). An opposite action
    closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. Because the
    re-anchored bracket stop can move away from the entry, an added ``stop_loss_pct``
    loss exit from the actual average entry price is checked on completed bars. When a
    position has no recorded brackets (e.g. after a restart) they are rebuilt from the
    actual average entry price and the configured distances; a net position without a
    strategy position record is closed. Stop exits cancel open orders and latch
    reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    added stop from the actual fill, bracket rebuild after restart and exit latch.
    """

    def __init__(self, config: EmaChannelMacdScalpingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_distance < 0.0001 or config.take_profit_distance < 0.0001:
            raise ValueError("stop_loss_distance and take_profit_distance must be at least 0.0001")
        if config.ema_fast_period >= config.ema_slow_period:
            raise ValueError("ema_fast_period must be less than ema_slow_period")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("macd_fast_period must be less than macd_slow_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_period))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_period))
        self._macd = _Macd(
            int(config.macd_fast_period),
            int(config.macd_slow_period),
            int(config.macd_signal_period),
        )
        self._previous_ema_fast: float | None = None
        self._previous_ema_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        actions = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._take_profit_hit(long=is_long, high=high, low=low):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return

        if not actions or self._has_pending():
            return

        # The final source statement determines the net action when conditions overlap.
        side = actions[-1]
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            # Same-side action: the source re-anchors the brackets to this close.
            self._set_brackets(long=is_long, close=close)
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(long=side == OrderSide.BUY, close=price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        self._clear_brackets()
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
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No recorded brackets (e.g. after a restart): rebuild them from the actual fill.
            self._set_brackets(long=is_long, close=entry)
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low <= self._stop_price or low * 100.0 <= entry * (100.0 - pct)
        return high >= self._stop_price or high * 100.0 >= entry * (100.0 + pct)

    def _take_profit_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        if long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[OrderSide, ...]:
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        histogram = self._macd.update_raw(close)
        if not self._ema_fast.initialized or not self._ema_slow.initialized or not self._macd.initialized:
            return ()

        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        if self._previous_ema_fast is None or self._previous_ema_slow is None:
            actions: tuple[OrderSide, ...] = ()
        elif trade:
            actions = _signal_sequence(
                close=close,
                ema_fast=ema_fast,
                ema_slow=ema_slow,
                previous_ema_fast=self._previous_ema_fast,
                previous_ema_slow=self._previous_ema_slow,
                macd_histogram=histogram,
            )
        else:
            actions = ()
        self._previous_ema_fast = ema_fast
        self._previous_ema_slow = ema_slow
        return actions

    def _set_brackets(self, *, long: bool, close: float) -> None:
        stop_distance = float(self.config.stop_loss_distance)
        take_profit_distance = float(self.config.take_profit_distance)
        if long:
            self._stop_price = close - stop_distance
            self._take_profit_price = close + take_profit_distance
        else:
            self._stop_price = close + stop_distance
            self._take_profit_price = close - take_profit_distance

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._macd.reset()
        self._previous_ema_fast = None
        self._previous_ema_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
