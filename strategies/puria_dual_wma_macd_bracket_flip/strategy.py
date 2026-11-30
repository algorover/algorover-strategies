from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, WeightedMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "puria-dual-wma-macd-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class PuriaDualWmaMacdBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 5
    slow_wma1_length: PositiveInt = 85
    slow_wma2_length: PositiveInt = 75
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    take_profit_ticks: PositiveInt = 30
    stop_loss_ticks: PositiveInt = 10
    trailing_stop_ticks: PositiveInt = 5
    trailing_offset_ticks: int = 0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PuriaDualWmaMacdBracketFlip(Strategy):
    """Puria dual-WMA/MACD cross flip with tick-scaled bracket exits.

    FMZ index 5602 (Golden-Cross-Dead-Cross-Dual-Moving-Average-MACD-Trend-Tracking-
    Strategy.md). Long when EMA(5) on close crosses above WMA(85) and WMA(75) on low
    with MACD histogram > 0; short mirror with hist < 0. Pine ``strategy.exit`` tick
    distances (30/10/5) scale by ``instrument.price_increment`` at runtime. Source
    ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.
    2026-08-21: tick bracket/trail exits run before pending gate; Pine
    ``trail_offset=na`` defaults trailing distance to ``trail_points``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A signal against an
    open position closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. The source tick bracket (anchored to the
    signal-bar close) is kept; after a restart it is rebuilt from the actual average
    entry, and a net position without a strategy position record is closed. Bracket
    exits latch until flat with nothing pending.
    """

    def __init__(self, config: PuriaDualWmaMacdBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= min(config.slow_wma1_length, config.slow_wma2_length):
            raise ValueError("fast_ema_length must be less than both slow WMA lengths")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_ticks < 1:
            raise ValueError("stop_loss_ticks must be at least 1")
        if config.trailing_offset_ticks < 0:
            raise ValueError("trailing_offset_ticks cannot be negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow1 = WeightedMovingAverage(int(config.slow_wma1_length))
        self._slow2 = WeightedMovingAverage(int(config.slow_wma2_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._prev_fast: float | None = None
        self._prev_slow1: float | None = None
        self._prev_slow2: float | None = None
        self._entry_price: float = 0.0
        self._trail_extreme: float | None = None
        self._tick_size = 0.01
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._tick_size = self.instrument.price_increment.as_double()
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            self._entry_price = 0.0
            self._trail_extreme = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return

        if signals["long"] and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open_deferred(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open_deferred(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow1 = self._prev_slow1
        prev_slow2 = self._prev_slow2

        self._fast.update_raw(close)
        self._slow1.update_raw(low)
        self._slow2.update_raw(low)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)

        if not all(
            x.initialized
            for x in (self._fast, self._slow1, self._slow2, self._macd_signal)
        ):
            return None

        fast_val = float(self._fast.value)
        slow1_val = float(self._slow1.value)
        slow2_val = float(self._slow2.value)
        hist = macd_line - float(self._macd_signal.value)

        long_sig = short_sig = False
        if trade and prev_fast is not None and prev_slow1 is not None and prev_slow2 is not None:
            cross_up1 = _crossed_over(prev_fast, prev_slow1, fast_val, slow1_val)
            cross_up2 = _crossed_over(prev_fast, prev_slow2, fast_val, slow2_val)
            cross_dn1 = _crossed_under(prev_fast, prev_slow1, fast_val, slow1_val)
            cross_dn2 = _crossed_under(prev_fast, prev_slow2, fast_val, slow2_val)
            long_sig = cross_up1 and cross_up2 and hist > 0.0
            short_sig = cross_dn1 and cross_dn2 and hist < 0.0

        self._prev_fast = fast_val
        self._prev_slow1 = slow1_val
        self._prev_slow2 = slow2_val
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _risk_exit(self, side: str, high: float, low: float) -> bool:
        tick = self._tick_size
        tp = int(self.config.take_profit_ticks) * tick
        sl = int(self.config.stop_loss_ticks) * tick
        trail_pts = int(self.config.trailing_stop_ticks)
        trail_off = int(self.config.trailing_offset_ticks)
        trail_off_eff = trail_off if trail_off >= 1 else trail_pts
        entry = self._entry_price

        if side == "LONG":
            if sl > 0.0 and low <= entry - sl:
                return True
            if tp > 0.0 and high >= entry + tp:
                return True
            if trail_pts >= 1 and trail_off_eff >= 1:
                activation = entry + trail_pts * tick
                if self._trail_extreme is None and high >= activation:
                    self._trail_extreme = high
                elif self._trail_extreme is not None:
                    self._trail_extreme = max(self._trail_extreme, high)
                if (
                    self._trail_extreme is not None
                    and low <= self._trail_extreme - trail_off_eff * tick
                ):
                    return True
            return False

        if sl > 0.0 and high >= entry + sl:
            return True
        if tp > 0.0 and low <= entry - tp:
            return True
        if trail_pts >= 1 and trail_off_eff >= 1:
            activation = entry - trail_pts * tick
            if self._trail_extreme is None and low <= activation:
                self._trail_extreme = low
            elif self._trail_extreme is not None:
                self._trail_extreme = min(self._trail_extreme, low)
            if (
                self._trail_extreme is not None
                and high >= self._trail_extreme + trail_off_eff * tick
            ):
                return True
        return False

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._entry_price <= 0.0:
            # Restart without bracket state: rebuild the source tick bracket from the actual fill.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._entry_price = entry
            self._trail_extreme = None
        return self._risk_exit("LONG" if is_long else "SHORT", high, low)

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

    def _open_deferred(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._entry_price = price
            self._trail_extreme = None

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open_deferred(side, price)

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
        self._fast.reset()
        self._slow1.reset()
        self._slow2.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._prev_fast = None
        self._prev_slow1 = None
        self._prev_slow2 = None
        self._entry_price = 0.0
        self._trail_extreme = None
        self._exit_pending = False
        self._deferred_entry = None
