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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema5-8-13-cross-pct-trail-flip"


class Ema5813CrossPctTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 5
    ema_mid_length: PositiveInt = 8
    ema_slow_length: PositiveInt = 13
    trail_offset: PositiveFloat = 0.10
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class Ema5813CrossPctTrailFlip(Strategy):
    """EMA5 dual-cross EMA8/EMA13 with percent trailing stop flip.

    FMZ index 4301 (Multi-Timeframe-EMA-Crossover-Trend-Following-Strategy-with-Support-Resistance-and-Smart-Trailing-Stop-System.md).
    Long on ``crossover(ema5, ema8)`` and ``crossover(ema5, ema13)``; short mirrored.
    Trailing stop uses Pine literal ``high * (1 - trailOffset)`` with default
    ``trailOffset=0.10`` (plot-only hourly S/R omitted). Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite crossover closes reduce-only first and defers the
    new entry (and its trail arming) until ``on_position_closed`` proves the account flat
    with no pending orders. The entry-anchored ratcheting trail is the loss exit; when it is
    not armed for an open position (restart) it is armed from the actual average entry
    price. A trail breach, or a net position without a strategy position record, latches
    (cancel open orders, keep closing reduce-only) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    trail fallback from avg_px_open and exit latch.
    """

    def __init__(self, config: Ema5813CrossPctTrailFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_mid_length:
            raise ValueError("ema_fast_length must be less than ema_mid_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.trail_offset < 1.0:
            raise ValueError("trail_offset must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema5 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema8 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema13 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._prev_ema5: float | None = None
        self._prev_ema8: float | None = None
        self._prev_ema13: float | None = None
        self._vol_stop = 0.0
        self._max_high = 0.0
        self._min_low = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        buy_sig, sell_sig = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._trail_hit(high=high, low=low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if buy_sig:
            side = OrderSide.BUY
        elif sell_sig:
            side = OrderSide.SELL
        else:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, high, low)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._arm_and_enter(side, close, high, low)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_trail()
        if self._deferred_entry is None:
            return
        side, price, high, low = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._arm_and_enter(side, price, high, low)

    def _arm_and_enter(self, side: OrderSide, price: float, high: float, low: float) -> None:
        if side == OrderSide.BUY:
            self._arm_trail(high=high, is_long=True)
        else:
            self._arm_trail(low=low, is_long=False)
        self._enter(side, price)

    def _trail_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._vol_stop <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._arm_trail(high=entry, low=entry, is_long=is_long)
        self._update_trail(high=high, low=low, is_long=is_long)
        hit = (is_long and low <= self._vol_stop) or (not is_long and high >= self._vol_stop)
        if hit:
            self._clear_trail()
        return hit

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._ema5.update_raw(close)
        self._ema8.update_raw(close)
        self._ema13.update_raw(close)
        buy_sig = sell_sig = False
        if (
            trade
            and self._ema5.initialized
            and self._ema8.initialized
            and self._ema13.initialized
            and self._prev_ema5 is not None
            and self._prev_ema8 is not None
            and self._prev_ema13 is not None
        ):
            ema5 = float(self._ema5.value)
            ema8 = float(self._ema8.value)
            ema13 = float(self._ema13.value)
            buy_sig = (
                _crossed_over(self._prev_ema5, self._prev_ema8, ema5, ema8)
                and _crossed_over(self._prev_ema5, self._prev_ema13, ema5, ema13)
            )
            sell_sig = (
                _crossed_under(self._prev_ema5, self._prev_ema8, ema5, ema8)
                and _crossed_under(self._prev_ema5, self._prev_ema13, ema5, ema13)
            )
        if self._ema5.initialized:
            self._prev_ema5 = float(self._ema5.value)
            self._prev_ema8 = float(self._ema8.value)
            self._prev_ema13 = float(self._ema13.value)
        return buy_sig, sell_sig

    def _arm_trail(self, *, high: float = 0.0, low: float = 0.0, is_long: bool) -> None:
        offset = float(self.config.trail_offset)
        if is_long:
            self._max_high = high
            self._vol_stop = high * (1.0 - offset)
        else:
            self._min_low = low
            self._vol_stop = low * (1.0 + offset)

    def _update_trail(self, *, high: float, low: float, is_long: bool) -> None:
        offset = float(self.config.trail_offset)
        if is_long:
            self._max_high = max(self._max_high, high)
            self._vol_stop = max(self._vol_stop, self._max_high * (1.0 - offset))
        else:
            self._min_low = min(self._min_low, low)
            self._vol_stop = min(self._vol_stop, self._min_low * (1.0 + offset))

    def _clear_trail(self) -> None:
        self._vol_stop = 0.0
        self._max_high = 0.0
        self._min_low = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._exit_pending = False
        self._deferred_entry = None
        self._prev_ema5 = self._prev_ema8 = self._prev_ema13 = None
        self._clear_trail()
