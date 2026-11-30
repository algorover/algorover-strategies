from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        ph = highs[center] if highs[center] >= max(highs[:center] + highs[center + 1 :]) else None
        pl = lows[center] if lows[center] <= min(lows[:center] + lows[center + 1 :]) else None
        return ph, pl

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


STRATEGY_SLUG = "ema-pivot-trail-bracket-flip"


class EmaPivotTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 8
    pivot_bars: PositiveInt = 3
    order_distance_pct: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 3.0
    trail_trigger_pct: PositiveFloat = 0.15
    trail_offset_pct: PositiveFloat = 0.10
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaPivotTrailBracketFlip(Strategy):
    """EMA slope pivot stop entries with bracket and trailing exits.

    FMZ index 4633 (Multi-dimensional-Trend-Trading-System-with-EMA-and-Dynamic-Trailing-Stop.md).
    Rising/falling EMA8 filter; buy-stop at pivot high when close is below pivot
    minus order distance; sell-stop at pivot low symmetrically. MT5 point SL/TP/
    trail inputs converted to percent preserving 150:300:50:15:10 ratios. Pine
  ``strategy.order`` stop entries approximated with same-bar high/low trigger
    checks. Session filter defaults off (start/end hour 0). Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.

    Entries are market orders submitted only when flat with no pending orders (armed
    pivot levels are strategy-local, never resting venue orders), each sized through the
    shared managed capital-fraction decision with the Runtime exposure snapshot. Stop,
    trailing and take-profit hits cancel open orders and latch reduce-only closing until
    flat with nothing pending (no same-bar re-entry). A position without recorded bracket
    state (restart) gets stop/take-profit rebuilt from ``avg_px_open``; a net position
    without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    bracket rebuild.
    """

    def __init__(self, config: EmaPivotTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if not 0 < config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be above 0 and below 100")
        if not 0 < config.trail_offset_pct < 100:
            raise ValueError("trail_offset_pct must be above 0 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_ema: float | None = None
        self._pivots = _PivotTracker(int(config.pivot_bars), int(config.pivot_bars))
        self._last_pivot_high: float | None = None
        self._last_pivot_low: float | None = None
        self._armed_long_stop: float | None = None
        self._armed_short_stop: float | None = None
        self._entry_price = 0.0
        self._vol_stop = 0.0
        self._take_profit = 0.0
        self._trail_active = False
        self._apex_high = 0.0
        self._apex_low = 0.0
        self._exit_pending = False
        self._deferred_entry = None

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
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        exit_hit = False
        if in_position and not self._exit_pending:
            if self._vol_stop <= 0.0 and not self._rebuild_bracket(is_long):
                exit_hit = True
            else:
                self._manage_exit(high=high, low=low, close=close, is_long=is_long)
                exit_hit = (
                    (is_long and (low <= self._vol_stop or high >= self._take_profit))
                    or (is_short and (high >= self._vol_stop or low <= self._take_profit))
                )
            if exit_hit:
                self._clear_bracket()

        long_trig, short_trig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending() or in_position:
            return
        if long_trig:
            self._open_long(close)
        elif short_trig:
            self._open_short(close)

    def _rebuild_bracket(self, is_long: bool) -> bool:
        """Rebuild stop/take-profit for a position without recorded state (e.g. restart).

        Returns False when no strategy position record exists; the caller then exits.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        self._entry_price = entry
        self._trail_active = False
        if is_long:
            self._vol_stop = entry * (100.0 - sl) / 100.0
            self._take_profit = entry * (100.0 + tp) / 100.0
            self._apex_high = entry
        else:
            self._vol_stop = entry * (100.0 + sl) / 100.0
            self._take_profit = entry * (100.0 - tp) / 100.0
            self._apex_low = entry
        return True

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema.update_raw(close)
        ph, pl = self._pivots.update(high, low)
        if ph is not None:
            self._last_pivot_high = ph
        if pl is not None:
            self._last_pivot_low = pl
        long_trig = short_trig = False
        if not trade or not self._ema.initialized or self._prev_ema is None:
            if self._ema.initialized:
                self._prev_ema = float(self._ema.value)
            return long_trig, short_trig
        ema = float(self._ema.value)
        bullish = ema > self._prev_ema
        bearish = ema < self._prev_ema
        dist = float(self.config.order_distance_pct) / 100.0
        if (
            bullish
            and self._last_pivot_high is not None
            and close < self._last_pivot_high * (1.0 - dist)
        ):
            self._armed_long_stop = self._last_pivot_high
        if (
            bearish
            and self._last_pivot_low is not None
            and close > self._last_pivot_low * (1.0 + dist)
        ):
            self._armed_short_stop = self._last_pivot_low
        if self._armed_long_stop is not None and high >= self._armed_long_stop:
            long_trig = True
            self._armed_long_stop = None
        if self._armed_short_stop is not None and low <= self._armed_short_stop:
            short_trig = True
            self._armed_short_stop = None
        self._prev_ema = ema
        return long_trig, short_trig

    def _open_long(self, price: float) -> None:
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        tp_frac = float(self.config.take_profit_pct) / 100.0
        self._entry_price = price
        self._vol_stop = price * (1.0 - sl_frac)
        self._take_profit = price * (1.0 + tp_frac)
        self._apex_high = price
        self._trail_active = False
        if not self._enter(OrderSide.BUY, price):
            self._entry_price = self._vol_stop = self._take_profit = 0.0

    def _open_short(self, price: float) -> None:
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        tp_frac = float(self.config.take_profit_pct) / 100.0
        self._entry_price = price
        self._vol_stop = price * (1.0 + sl_frac)
        self._take_profit = price * (1.0 - tp_frac)
        self._apex_low = price
        self._trail_active = False
        if not self._enter(OrderSide.SELL, price):
            self._entry_price = self._vol_stop = self._take_profit = 0.0

    def _manage_exit(self, *, high: float, low: float, close: float, is_long: bool) -> None:
        entry = self._average_entry() or self._entry_price
        if entry <= 0.0:
            return
        trigger = float(self.config.trail_trigger_pct) / 100.0
        offset = float(self.config.trail_offset_pct) / 100.0
        if is_long:
            self._apex_high = max(self._apex_high, high)
            if not self._trail_active and self._apex_high >= entry * (1.0 + trigger):
                self._trail_active = True
            if self._trail_active:
                trail_stop = self._apex_high * (1.0 - offset)
                self._vol_stop = max(self._vol_stop, trail_stop)
        else:
            self._apex_low = min(self._apex_low, low) if self._apex_low > 0.0 else low
            if not self._trail_active and self._apex_low <= entry * (1.0 - trigger):
                self._trail_active = True
            if self._trail_active:
                trail_stop = self._apex_low * (1.0 + offset)
                self._vol_stop = min(self._vol_stop, trail_stop) if self._vol_stop > 0.0 else trail_stop
        self._entry_price = entry

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open) if positions[0].avg_px_open else 0.0

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._vol_stop = 0.0
        self._take_profit = 0.0
        self._trail_active = False
        self._apex_high = self._apex_low = 0.0
        self._armed_long_stop = self._armed_short_stop = None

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._prev_ema = None
        self._pivots.reset()
        self._last_pivot_high = self._last_pivot_low = None
        self._clear_bracket()
        self._exit_pending = False
