from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import (
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-rsi-dual-moving-average"


class DynamicRsiDualMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    long_entry_rsi_max: float = 20.0
    position_exit_rsi_min: float = 80.0
    short_entry_rsi_min: float = 80.0
    short_exit_rsi_max: float = 10.0
    sma_length: PositiveInt = 200
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 80
    take_profit_ticks: int = 100000000
    stop_loss_ticks: int = 5000
    trail_points_ticks: int = 1000
    trail_offset_ticks: int = 0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicRsiDualMovingAverage(Strategy):
    """Trade RSI extremes on opposite sides of SMA200 with tick-based exits.

    FMZ 444959 uses hourly bars. Pine numeric EMA expressions act as readiness
    gates, so entries compare price only with SMA200 while EMA20 and EMA80 must
    merely be initialized. A trailing exit is enabled only when both trailing
    inputs are positive, matching the source conversion of zero to ``na``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes reduce-only first and opens the new side
    only in ``on_position_closed`` once flat with no pending orders. The tick stop-loss is
    mandatory (``stop_loss_ticks >= 1``); stop, take-profit, trailing and signal exits
    latch (cancel open orders, keep closing reduce-only) until flat with nothing pending,
    and a net position without exit levels is closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    mandatory tick stop and exit latch.
    """

    def __init__(self, config: DynamicRsiDualMovingAverageConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_ticks < 1:
            raise ValueError("stop_loss_ticks must be at least 1")
        tick_fields = (
            config.take_profit_ticks,
            config.stop_loss_ticks,
            config.trail_points_ticks,
            config.trail_offset_ticks,
        )
        if any(value < 0 for value in tick_fields):
            raise ValueError("exit tick values must be non-negative")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0
        self._trailing_stop_price = 0.0
        self._trail_active = False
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

        signals = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._stop_loss_price <= 0.0
            or self._risk_exit_hit(is_long=is_long, high=high, low=low)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return

        long_entry, long_exit, short_entry, short_exit = signals
        if is_long:
            if short_entry:
                self._reverse(OrderSide.SELL, close)
            elif long_exit:
                self._latch_exit(True)
            return
        if is_short:
            if long_entry:
                self._reverse(OrderSide.BUY, close)
            elif short_exit:
                self._latch_exit(True)
            return

        self._clear_exits()
        if long_entry:
            self._enter(OrderSide.BUY, close)
        elif short_entry:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        """Update indicators and return long-entry, long-exit, short-entry, short-exit."""
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._sma.update_raw(close)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        if not all(
            indicator.initialized
            for indicator in (self._rsi, self._sma, self._ema_fast, self._ema_slow)
        ):
            return None
        return self.evaluate_signals(
            close=close,
            low=bar.low.as_double(),
            rsi=float(self._rsi.value) * 100.0,
            sma=float(self._sma.value),
            ema_fast=float(self._ema_fast.value),
            long_entry_rsi_max=float(self.config.long_entry_rsi_max),
            position_exit_rsi_min=float(self.config.position_exit_rsi_min),
            short_entry_rsi_min=float(self.config.short_entry_rsi_min),
            short_exit_rsi_max=float(self.config.short_exit_rsi_max),
        )

    @staticmethod
    def evaluate_signals(
        *,
        close: float,
        low: float,
        rsi: float,
        sma: float,
        ema_fast: float,
        long_entry_rsi_max: float = 20.0,
        position_exit_rsi_min: float = 80.0,
        short_entry_rsi_min: float = 80.0,
        short_exit_rsi_max: float = 10.0,
    ) -> tuple[bool, bool, bool, bool]:
        """Return the four source signals after all indicators are initialized."""
        long_entry = rsi <= long_entry_rsi_max and close >= sma
        long_exit = rsi >= position_exit_rsi_min
        short_entry = rsi >= short_entry_rsi_min and close <= sma
        short_exit = low <= ema_fast and rsi <= short_exit_rsi_max
        return long_entry, long_exit, short_entry, short_exit

    def _risk_exit_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if is_long:
            fixed_hit = (
                self._take_profit_price > 0.0 and high >= self._take_profit_price
            ) or (self._stop_loss_price > 0.0 and low <= self._stop_loss_price)
        else:
            fixed_hit = (
                self._take_profit_price > 0.0 and low <= self._take_profit_price
            ) or (self._stop_loss_price > 0.0 and high >= self._stop_loss_price)
        if fixed_hit:
            return True
        return self._update_trailing_stop(is_long=is_long, high=high, low=low)

    def _update_trailing_stop(self, *, is_long: bool, high: float, low: float) -> bool:
        if self.config.trail_points_ticks < 1 or self.config.trail_offset_ticks < 1:
            return False
        tick_size = self._tick_size()
        activation_distance = self.config.trail_points_ticks * tick_size
        offset_distance = self.config.trail_offset_ticks * tick_size
        if is_long:
            if high >= self._entry_price + activation_distance:
                self._trail_active = True
                self._trailing_stop_price = max(
                    self._trailing_stop_price,
                    high - offset_distance,
                )
            return self._trail_active and low <= self._trailing_stop_price
        if low <= self._entry_price - activation_distance:
            self._trail_active = True
            candidate = low + offset_distance
            self._trailing_stop_price = (
                candidate
                if self._trailing_stop_price == 0.0
                else min(self._trailing_stop_price, candidate)
            )
        return self._trail_active and high >= self._trailing_stop_price

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_exits()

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
        self._clear_exits()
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
        self._set_exits(side=side, entry_price=price)

    def _set_exits(self, *, side: OrderSide, entry_price: float) -> None:
        tick_size = self._tick_size()
        self._entry_price = entry_price
        if side == OrderSide.BUY:
            self._take_profit_price = (
                entry_price + self.config.take_profit_ticks * tick_size
                if self.config.take_profit_ticks >= 1
                else 0.0
            )
            self._stop_loss_price = (
                entry_price - self.config.stop_loss_ticks * tick_size
                if self.config.stop_loss_ticks >= 1
                else 0.0
            )
        else:
            self._take_profit_price = (
                entry_price - self.config.take_profit_ticks * tick_size
                if self.config.take_profit_ticks >= 1
                else 0.0
            )
            self._stop_loss_price = (
                entry_price + self.config.stop_loss_ticks * tick_size
                if self.config.stop_loss_ticks >= 1
                else 0.0
            )
        self._trail_active = False
        self._trailing_stop_price = 0.0

    def _tick_size(self) -> float:
        assert self.instrument is not None
        return self.instrument.price_increment.as_double()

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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_exits(self) -> None:
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0
        self._trailing_stop_price = 0.0
        self._trail_active = False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._sma.reset()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._clear_exits()
        self._exit_pending = False
        self._deferred_entry = None
