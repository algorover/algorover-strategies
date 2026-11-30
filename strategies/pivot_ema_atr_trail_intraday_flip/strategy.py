from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-ema-atr-trail-intraday-flip"


class _ClosePivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._window = left + right + 1
        self._closes: deque[float] = deque(maxlen=self._window)
        self.upper_price = 0.0
        self.lower_price = 0.0
        self._seeded = False

    def update(self, close: float) -> None:
        self._closes.append(close)
        if len(self._closes) < self._window:
            return
        values = list(self._closes)
        center = self._left
        pivot_high = values[center]
        pivot_low = values[center]
        if pivot_high >= max(values[:center] + values[center + 1 :]):
            self.upper_price = pivot_high
            self._seeded = True
        elif self._seeded:
            pass
        if pivot_low <= min(values[:center] + values[center + 1 :]):
            self.lower_price = pivot_low
            self._seeded = True

    def reset(self) -> None:
        self._closes.clear()
        self.upper_price = 0.0
        self.lower_price = 0.0
        self._seeded = False


class PivotEmaAtrTrailIntradayFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 10
    pivot_right: PositiveInt = 15
    ema_length: PositiveInt = 150
    atr_length: PositiveInt = 14
    atr_long_factor: PositiveFloat = 3.2
    atr_short_factor: PositiveFloat = 3.2
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class PivotEmaAtrTrailIntradayFlip(Strategy):
    """Close pivot breakout with EMA filter, ATR trail stop, and timed flat.

    FMZ index 5483 (跨时间段移动量策略Intraday-Pivot-Breakout-Strategy.md). Pine
    ``ta.pivothigh/pivotlow`` on close with sticky levels; long when high crosses
    upper pivot with close >= EMA150, short on low crossing lower pivot with close
    <= EMA150; ATR trailing stop while open; ``strategy.close_all`` at 14:55 UTC.
    Backtest ``period:1d`` conflicts with intraday logic → ``1-HOUR-LAST-EXTERNAL``
    (``basePeriod:1h``).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); entries only happen when flat
    with no pending orders (no reversal). The ATR trailing stop, anchored at the entry
    close and only ratcheting in favor, is the loss exit; it and the timed flat cancel
    open orders and close reduce-only, latching until flat with nothing pending. An open
    position without stop state (for example after a restart) rebuilds the stop from the
    actual average fill (``avg_px_open``) minus/plus the current ATR multiple; a net
    position without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, trail exit latch and
    restart stop rebuild.
    """

    def __init__(self, config: PivotEmaAtrTrailIntradayFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_long_factor < 0.1 or config.atr_short_factor < 0.1:
            raise ValueError("atr_long_factor and atr_short_factor must be at least 0.1")
        self._exit_pending = False
        self._deferred_entry = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _ClosePivotTracker(int(config.pivot_left), int(config.pivot_right))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._long_stop = 0.0
        self._short_stop = 0.0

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._pivots.update(close)
        self._ema.update_raw(close)
        self._atr.handle_bar(bar)
        if not trade:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending and self._latch_exit(in_position):
            return
        if self._has_pending():
            return
        if not self._ema.initialized or not self._atr.initialized or not self._pivots._seeded:
            self._prev_high = high
            self._prev_low = low
            return
        ema = float(self._ema.value)
        atr = float(self._atr.value)
        tick = self.instrument.price_increment.as_double()
        upper = self._pivots.upper_price
        lower = self._pivots.lower_price
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if dt.hour == 14 and dt.minute == 55 and in_position:
            self._clear_stops()
            self._latch_exit(in_position)
            self._prev_high = high
            self._prev_low = low
            return
        long_stop = close - atr * float(self.config.atr_long_factor)
        short_stop = close + atr * float(self.config.atr_short_factor)
        stop_hit = False
        if is_long:
            if self._long_stop <= 0.0:
                # Restart without stop state: rebuild from the actual average fill.
                entry = self._strategy_entry()
                stop_hit = entry is None
                if entry is not None:
                    rebuilt = entry - atr * float(self.config.atr_long_factor)
                    self._long_stop = max(rebuilt, long_stop)
            else:
                self._long_stop = max(self._long_stop, long_stop)
            stop_hit = stop_hit or close <= self._long_stop
        elif is_short:
            if self._short_stop <= 0.0:
                entry = self._strategy_entry()
                stop_hit = entry is None
                if entry is not None:
                    rebuilt = entry + atr * float(self.config.atr_short_factor)
                    self._short_stop = min(rebuilt, short_stop)
            else:
                self._short_stop = min(self._short_stop, short_stop)
            stop_hit = stop_hit or close >= self._short_stop
        if stop_hit:
            self._clear_stops()
            self._latch_exit(in_position)
            self._prev_high = high
            self._prev_low = low
            return
        prev_high = self._prev_high
        prev_low = self._prev_low
        self._prev_high = high
        self._prev_low = low
        if prev_high is None or prev_low is None:
            return
        long_break = prev_high <= upper + tick and high > upper + tick
        short_break = prev_low >= lower - tick and low < lower - tick
        if in_position:
            return
        if long_break and close >= ema:
            self._enter(OrderSide.BUY, close)
            self._long_stop = long_stop
        elif short_break and close <= ema:
            self._enter(OrderSide.SELL, close)
            self._short_stop = short_stop

    def _clear_stops(self) -> None:
        self._long_stop = 0.0
        self._short_stop = 0.0

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._ema.reset()
        self._atr.reset()
        self._prev_high = None
        self._prev_low = None
        self._long_stop = 0.0
        self._short_stop = 0.0
        self._exit_pending = False
