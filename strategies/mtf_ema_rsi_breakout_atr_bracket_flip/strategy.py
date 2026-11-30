from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, RelativeStrengthIndex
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

STRATEGY_SLUG = "mtf-ema-rsi-breakout-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfEmaRsiBreakoutAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.0
    tp_ratio: PositiveFloat = 3.0
    trail_trigger_ratio: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEmaRsiBreakoutAtrBracketFlip(Strategy):
    """EMA trend, RSI filter, and prior-bar breakout with ATR bracket exits.

    FMZ index 4087 (Multi-Timeframe-Trend-Breakout-Strategy-with-RSI-Filter-and-ATR-Based-
    Risk-Management.md). Executable Pine: sticky ``ema9 > ema21`` / ``ema9 < ema21`` trend,
    ``rsi > 50`` / ``rsi < 50``, breakout ``close > high[1]`` / ``close < low[1]``;
    ``strategy.exit`` uses ``2*ATR`` stop, ``3:1`` TP, and trailing after 50% of TP distance.
    Source has no ``period`` header; chart TF assumed ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-18: per-bar ``bull_trend``/``bear_trend`` like Pine (not sticky when EMAs equal).

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    An opposite signal closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. Bracket exits latch reduce-only closes until actually
    flat. A position without bracket state (restart: entry ATR unknown) or without a
    strategy position record is closed through the same latch. Note: the NautilusTrader
    RSI is on a 0-1 scale while the gates compare with 50 (kept unchanged by owner decision).
    """

    def __init__(self, config: MtfEmaRsiBreakoutAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._trail_points = 0.0
        self._trail_offset = 0.0
        self._trail_extreme: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and (
            not self._has_position_record()
            or self._entry_price <= 0.0
            or self._manage_exit(long=is_long, high=high, low=low)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending() or (not long_sig and not short_sig):
            return

        if long_sig and not is_long:
            self._open_or_flip(OrderSide.BUY, close, flip=is_short)
        elif short_sig and not is_short:
            self._open_or_flip(OrderSide.SELL, close, flip=is_long)

    def _open_or_flip(self, side: OrderSide, close: float, *, flip: bool) -> None:
        if flip:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, close: float) -> None:
        self._set_brackets(entry=close, long=side == OrderSide.BUY)
        if not self._enter(side, close):
            self._clear_brackets()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, close)

    def _has_position_record(self) -> bool:
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        prev_ema_fast = self._prev_ema_fast
        prev_ema_slow = self._prev_ema_slow
        prev_high = self._prev_high
        prev_low = self._prev_low

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)

        long_sig = short_sig = False
        if (
            trade
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and prev_high is not None
            and prev_low is not None
            and prev_ema_fast is not None
            and prev_ema_slow is not None
        ):
            ema_fast = float(self._ema_fast.value)
            ema_slow = float(self._ema_slow.value)
            rsi_val = float(self._rsi.value)
            bull_trend = _crossed_over(prev_ema_fast, prev_ema_slow, ema_fast, ema_slow) or ema_fast > ema_slow
            bear_trend = _crossed_under(prev_ema_fast, prev_ema_slow, ema_fast, ema_slow) or ema_fast < ema_slow
            long_sig = bull_trend and rsi_val > 50.0 and close > prev_high
            short_sig = bear_trend and rsi_val < 50.0 and close < prev_low

        self._prev_ema_fast = float(self._ema_fast.value) if self._ema_fast.initialized else None
        self._prev_ema_slow = float(self._ema_slow.value) if self._ema_slow.initialized else None
        self._prev_high = high
        self._prev_low = low
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        stop_dist = float(self._atr.value) * float(self.config.atr_stop_mult)
        self._trail_points = stop_dist * float(self.config.tp_ratio) * float(self.config.trail_trigger_ratio)
        self._trail_offset = stop_dist
        self._trail_extreme = None
        self._trail_active = False
        self._entry_price = entry
        if long:
            self._stop_price = entry - stop_dist
            self._take_profit = entry + stop_dist * float(self.config.tp_ratio)
        else:
            self._stop_price = entry + stop_dist
            self._take_profit = entry - stop_dist * float(self.config.tp_ratio)

    def _manage_exit(self, *, long: bool, high: float, low: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        if long:
            if high >= self._take_profit:
                return True
            if not self._trail_active and high >= self._entry_price + self._trail_points:
                self._trail_active = True
                self._trail_extreme = high
            if self._trail_active:
                self._trail_extreme = max(self._trail_extreme or high, high)
                trail_stop = (self._trail_extreme or high) - self._trail_offset
                if low <= trail_stop:
                    return True
            if low <= self._stop_price:
                return True
        else:
            if low <= self._take_profit:
                return True
            if not self._trail_active and low <= self._entry_price - self._trail_points:
                self._trail_active = True
                self._trail_extreme = low
            if self._trail_active:
                self._trail_extreme = min(self._trail_extreme or low, low)
                trail_stop = (self._trail_extreme or low) + self._trail_offset
                if high >= trail_stop:
                    return True
            if high >= self._stop_price:
                return True
        return False

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._trail_points = 0.0
        self._trail_offset = 0.0
        self._trail_extreme = None
        self._trail_active = False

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
        self._rsi.reset()
        self._atr.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
