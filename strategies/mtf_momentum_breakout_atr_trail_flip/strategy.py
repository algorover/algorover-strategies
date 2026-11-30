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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-momentum-breakout-atr-trail-flip"
MIN_ATR_MULT = 0.1


class MtfMomentumBreakoutAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveInt = 70
    rsi_oversold: PositiveInt = 30
    breakout_period: PositiveInt = 5
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_trail_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfMomentumBreakoutAtrTrailFlip(Strategy):
    """EMA trend plus RSI-filtered breakout with ATR stop and trail.

    FMZ index 4063 (Multi-Timeframe-Momentum-Breakout-Trading-Strategy-with-Trend-Following-
    and-ATR-Risk-Management.md). Executable Pine: long when ``close > highest(high,5)[1]``,
    ``emaFast > emaSlow``, ``rsi < 70``; short mirror with ``lowest(low,5)[1]`` and ``rsi > 30``;
    ``strategy.exit`` uses ``1.5*ATR`` stop and trailing offset refreshed each bar per
    executable Pine. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The ATR
    stop/trail is armed only for an approved entry; exits latch: cancel open orders
    and keep closing reduce-only until actually flat. After a restart without stop
    state the stop is rebuilt from the average entry. Nautilus RSI is 0-1 while the
    thresholds use the Pine 0-100 scale; kept unchanged per owner decision.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart stop rebuild and exit latch.
    """

    def __init__(self, config: MtfMomentumBreakoutAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if float(config.atr_stop_mult) < MIN_ATR_MULT or float(config.atr_trail_mult) < MIN_ATR_MULT:
            raise ValueError(f"atr_stop_mult and atr_trail_mult must be >= {MIN_ATR_MULT}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._highs: deque[float] = deque(maxlen=int(config.breakout_period) + 1)
        self._lows: deque[float] = deque(maxlen=int(config.breakout_period) + 1)
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trail_offset = 0.0
        self._trail_extreme: float | None = None
        self._trail_active = False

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signal = self._signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._clear_brackets()
        exit_hit = in_position and not self._exit_pending and self._stop_hit(high, low, is_long)
        if self._exit_pending or exit_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending():
            return
        if signal == 1 and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signal == -1 and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _signal(self, bar: Bar) -> int:
        self._update_indicators(bar)
        long_sig, short_sig = self._entry_signals(bar.close.as_double())
        if long_sig:
            return 1
        if short_sig:
            return -1
        return 0

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """ATR stop and trail from the entry; rebuilt from the average entry after a restart."""
        if self._entry_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._set_brackets(entry=avg, long=is_long)
        self._refresh_exit_brackets(long=is_long)
        if self._stop_price <= 0.0:
            # No ATR-defined stop is available: exit rather than hold unprotected.
            return True
        return self._manage_exit(long=is_long, high=high, low=low)

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._highs.append(high)
        self._lows.append(low)

    def _entry_signals(self, close: float) -> tuple[bool, bool]:
        long_sig = short_sig = False
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and len(self._highs) > int(self.config.breakout_period)
        ):
            return long_sig, short_sig

        recent_highs = list(self._highs)[:-1]
        recent_lows = list(self._lows)[:-1]
        resistance = max(recent_highs[-int(self.config.breakout_period) :])
        support = min(recent_lows[-int(self.config.breakout_period) :])
        rsi_val = float(self._rsi.value)
        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)

        long_sig = (
            close > resistance
            and ema_fast > ema_slow
            and rsi_val < float(self.config.rsi_overbought)
        )
        short_sig = (
            close < support
            and ema_fast < ema_slow
            and rsi_val > float(self.config.rsi_oversold)
        )
        return long_sig, short_sig

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        self._update_indicators(bar)
        if not trade:
            return False, False
        return self._entry_signals(bar.close.as_double())

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        self._trail_extreme = None
        self._trail_active = False
        self._entry_price = entry
        self._refresh_exit_brackets(long=long)

    def _refresh_exit_brackets(self, *, long: bool) -> None:
        if not self._atr.initialized or self._entry_price <= 0.0:
            return
        stop_dist = float(self._atr.value) * float(self.config.atr_stop_mult)
        self._trail_offset = float(self._atr.value) * float(self.config.atr_trail_mult)
        if long:
            self._stop_price = self._entry_price - stop_dist
        else:
            self._stop_price = self._entry_price + stop_dist

    def _manage_exit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        trail_points = self._trail_offset
        if long:
            if not self._trail_active and high >= self._entry_price + trail_points:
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
            if not self._trail_active and low <= self._entry_price - trail_points:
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
        self._trail_offset = 0.0
        self._trail_extreme = None
        self._trail_active = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            self._set_brackets(entry=price, long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._clear_brackets()
