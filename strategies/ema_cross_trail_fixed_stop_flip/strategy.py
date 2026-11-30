from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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


STRATEGY_SLUG = "ema-cross-trail-fixed-stop-flip"


class EmaCrossTrailFixedStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 3
    ema_slow_length: PositiveInt = 8
    long_trail_pct: PositiveFloat = 7.0
    short_trail_pct: PositiveFloat = 7.0
    long_stop_pct: PositiveFloat = 2.0
    short_stop_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossTrailFixedStopFlip(Strategy):
    """EMA cross flip with trailing and fixed percent stops.

    FMZ index 4629 (Stock-Quant-Trading-Strategy-Combining-Exponential-Moving-Average-with-Trailing-Stop-Loss-and-Percentage-Stop-Loss.md).
    Long on ``crossover(fastEMA, slowEMA)``; short on ``crossunder``. While open,
    stop is ``max(trail_from_high, entry_fixed_stop)`` for longs and
    ``min(trail_from_low, entry_fixed_stop)`` for shorts. Source ``period: 10m``
    → ``1-HOUR-LAST-EXTERNAL``; EMA lengths rescaled 20/50 → 3/8.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The stop state is armed from the actual average entry price
    (``avg_px_open``) the first time the position is seen, which also rebuilds it after a
    restart; a net position without a strategy position record is closed. Stop exits
    cancel open orders and latch reduce-only closes until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    fill-anchored stop state with restart rebuild, and exit latch.
    """

    def __init__(self, config: EmaCrossTrailFixedStopFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_trail_pct", "short_trail_pct", "long_stop_pct", "short_stop_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._trail_stop = 0.0
        self._entry_price = 0.0
        self._max_high = 0.0
        self._min_low = 0.0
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
        buy_sig, sell_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high=high, low=low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not in_position:
            self._clear_stop()
        if buy_sig == sell_sig or self._has_pending():
            return
        side = OrderSide.BUY if buy_sig else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_stop()
        if self._deferred_entry is None:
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
        self._clear_stop()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        buy_sig = sell_sig = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and self._prev_fast is not None
            and self._prev_slow is not None
        ):
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            buy_sig = _crossed_over(self._prev_fast, self._prev_slow, fast, slow)
            sell_sig = _crossed_under(self._prev_fast, self._prev_slow, fast, slow)
        if self._fast.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        return buy_sig, sell_sig

    def _stop_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        """Refresh the fill-anchored trail/fixed stop and report a breach on this bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._trail_stop <= 0.0 or self._entry_price != entry:
            # First sight of the fill, or restart without stored state: arm from avg_px_open.
            self._arm_stop(entry=entry, is_long=is_long)
        if is_long:
            trail_frac = float(self.config.long_trail_pct) / 100.0
            pct = float(self.config.long_stop_pct)
            self._max_high = max(self._max_high, high)
            self._trail_stop = max(self._trail_stop, self._max_high * (1.0 - trail_frac))
            return low * 100.0 <= entry * (100.0 - pct) or low <= self._trail_stop
        trail_frac = float(self.config.short_trail_pct) / 100.0
        pct = float(self.config.short_stop_pct)
        self._min_low = min(self._min_low, low)
        self._trail_stop = min(self._trail_stop, self._min_low * (1.0 + trail_frac))
        return high * 100.0 >= entry * (100.0 + pct) or high >= self._trail_stop

    def _arm_stop(self, *, entry: float, is_long: bool) -> None:
        self._entry_price = entry
        if is_long:
            self._max_high = entry
            trail = entry * (1.0 - float(self.config.long_trail_pct) / 100.0)
            fixed = entry * (1.0 - float(self.config.long_stop_pct) / 100.0)
            self._trail_stop = max(trail, fixed)
        else:
            self._min_low = entry
            trail = entry * (1.0 + float(self.config.short_trail_pct) / 100.0)
            fixed = entry * (1.0 + float(self.config.short_stop_pct) / 100.0)
            self._trail_stop = min(trail, fixed)

    def _clear_stop(self) -> None:
        self._trail_stop = self._entry_price = self._max_high = self._min_low = 0.0

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._prev_fast = self._prev_slow = None
        self._fast.reset()
        self._slow.reset()
        self._clear_stop()
        self._exit_pending = False
        self._deferred_entry = None
