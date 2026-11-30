from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-bottom-rebound-momentum-breakthrough"


class TripleBottomReboundMomentumBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 20
    atr_period: PositiveInt = 14
    atr_factor: PositiveFloat = 2.0
    profit_factor: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class TripleBottomReboundMomentumBreakthrough(Strategy):
    """Port the executable Pine strategy while preserving its state behavior.

    The source resets all three stored lows whenever any low is missing. As a
    result, the triple-bottom breakout never becomes true and executable entries
    come from the fast/slow EMA crossovers. This implementation deliberately
    retains that behavior instead of repairing the source pattern detector.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed one
    BTC maps to ``order_fraction`` 0.639246 (1 x median daily close 63924.6 USDT over
    2026-05-22..2026-08-20 / 100000 at leverage 1). The source ATR stop (fixed at the
    entry signal bar) is the loss exit: a completed bar through it cancels orders and
    latches reduce-only closes until flat with nothing pending. After a restart, a
    position without bracket state gets both levels rebuilt from the actual average entry
    (``avg_px_open``) and the current ATR, or is closed by the same latch while ATR is not
    ready. A reversal closes first and opens the new side only after
    ``on_position_closed`` proves the account flat.
    """

    _TWO_HOURS_NS = 2 * 60 * 60 * 1_000_000_000

    def __init__(self, config: TripleBottomReboundMomentumBreakthroughConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.atr_factor < 0.01 or config.profit_factor < 0.01:
            raise ValueError("ATR bracket factors must be at least 0.01")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._previous_fast_ema: float | None = None
        self._previous_slow_ema: float | None = None
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._true_ranges: list[float] = []

        self._low1: float | None = None
        self._low2: float | None = None
        self._low3: float | None = None
        self._trend_down = False

        self._last_long_entry_ns: int | None = None
        self._last_short_entry_ns: int | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._bracket_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._bracket_args: tuple[float, float, float | None] = (0.0, 0.0, None)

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
            self._update_values(
                close=data.close.as_double(),
                high=data.high.as_double(),
                low=data.low.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._update_values(close=close, high=high, low=low)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_exit = False
        if in_position and not self._exit_pending:
            side = OrderSide.BUY if is_long else OrderSide.SELL
            if self._stop_price is None or self._bracket_side != side:
                self._rebuild_bracket(side, signals["atr"])
            if self._stop_price is None:
                stop_exit = True
            elif is_long:
                stop_exit = low <= self._stop_price
            else:
                stop_exit = high >= self._stop_price
        if self._exit_pending or stop_exit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if self._bracket_triggered(high=high, low=low, is_long=is_long, is_short=is_short):
            # Source take-profit leg (the stop leg is handled above).
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()
            return

        self._bracket_args = (close, high, signals["atr"])
        ts_event = int(bar.ts_event)
        if signals["long"] and self._interval_elapsed(self._last_short_entry_ns, ts_event):
            if not is_long:
                self._stage(OrderSide.BUY, close, opposite_open=is_short)
                self._last_long_entry_ns = ts_event
        elif signals["short"] and self._interval_elapsed(self._last_long_entry_ns, ts_event):
            if not is_short:
                self._stage(OrderSide.SELL, close, opposite_open=is_long)
                self._last_short_entry_ns = ts_event

    def _update_values(self, close: float, high: float, low: float) -> dict[str, bool | float | None]:
        """Update source indicators and return the current bar signal structure."""
        previous_fast = self._fast_ema
        previous_slow = self._slow_ema
        fast_alpha = 2.0 / (int(self.config.fast_length) + 1.0)
        slow_alpha = 2.0 / (int(self.config.slow_length) + 1.0)
        self._fast_ema = close if previous_fast is None else fast_alpha * close + (1.0 - fast_alpha) * previous_fast
        self._slow_ema = close if previous_slow is None else slow_alpha * close + (1.0 - slow_alpha) * previous_slow

        long_signal = (
            previous_fast is not None
            and previous_slow is not None
            and self._fast_ema > self._slow_ema
            and previous_fast <= previous_slow
        )
        short_signal = (
            previous_fast is not None
            and previous_slow is not None
            and self._fast_ema < self._slow_ema
            and previous_fast >= previous_slow
        )
        self._previous_fast_ema = previous_fast
        self._previous_slow_ema = previous_slow

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        period = int(self.config.atr_period)
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == period:
                self._atr = sum(self._true_ranges) / period
        else:
            self._atr = ((period - 1) * self._atr + true_range) / period

        long_breakout = self._update_source_bottom_state(close)
        return {
            "long": long_signal or long_breakout,
            "short": short_signal,
            "long_breakout": long_breakout,
            "atr": self._atr,
        }

    def _update_source_bottom_state(self, close: float) -> bool:
        """Reproduce the source reset order, including its unreachable breakout."""
        if self._low1 is None or self._low2 is None or self._low3 is None:
            self._low1 = None
            self._low2 = None
            self._low3 = None
        if self._low3 is None or close < self._low3:
            self._low1 = self._low2
            self._low2 = self._low3
            self._low3 = close
            self._trend_down = True
        if (
            self._trend_down
            and self._low2 is not None
            and self._low1 is not None
            and close > self._low2
            and close > self._low1
        ):
            self._trend_down = False
            return True
        return False

    def _interval_elapsed(self, opposite_entry_ns: int | None, current_ns: int) -> bool:
        return opposite_entry_ns is None or current_ns - opposite_entry_ns > self._TWO_HOURS_NS

    def _set_bracket(self, side: OrderSide, close: float, high: float, atr: float | None) -> None:
        self._bracket_side = side
        if atr is None:
            self._stop_price = None
            self._take_profit_price = None
            return
        if side == OrderSide.BUY:
            self._stop_price = close - float(self.config.atr_factor) * atr
            self._take_profit_price = close + float(self.config.profit_factor) * atr
        else:
            self._stop_price = high + float(self.config.atr_factor) * atr
            self._take_profit_price = close - float(self.config.profit_factor) * atr

    def _rebuild_bracket(self, side: OrderSide, atr: float | None) -> None:
        """Restart path: rebuild the ATR levels from the actual average entry."""
        entry = self._fill_price()
        if entry is None or atr is None:
            self._clear_bracket()
            return
        self._set_bracket(side, close=entry, high=entry, atr=atr)

    def _bracket_triggered(self, high: float, low: float, is_long: bool, is_short: bool) -> bool:
        if self._stop_price is None or self._take_profit_price is None:
            return False
        if is_long and self._bracket_side == OrderSide.BUY:
            return low <= self._stop_price or high >= self._take_profit_price
        if is_short and self._bracket_side == OrderSide.SELL:
            return high >= self._stop_price or low <= self._take_profit_price
        return False

    def _clear_bracket(self) -> None:
        self._stop_price = None
        self._take_profit_price = None
        self._bracket_side = None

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
        close, high, atr = self._bracket_args
        self._set_bracket(side, close=close, high=high, atr=atr)
        return True

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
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
        self._fast_ema = None
        self._slow_ema = None
        self._previous_fast_ema = None
        self._previous_slow_ema = None
        self._previous_close = None
        self._atr = None
        self._true_ranges.clear()
        self._low1 = None
        self._low2 = None
        self._low3 = None
        self._trend_down = False
        self._last_long_entry_ns = None
        self._last_short_entry_ns = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
        self._bracket_args = (0.0, 0.0, None)
