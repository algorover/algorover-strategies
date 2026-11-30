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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-pivot-volume-bracket"


class _PivotBandTracker:
    """Pine ``fixnan(pivothigh/pivotlow(left,right)[1])`` levels."""

    def __init__(self, left: int, right: int) -> None:
        self.left = left
        self.right = right
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self._ph_raw_prev: float | None = None
        self._pl_raw_prev: float | None = None
        self._resistance: float | None = None
        self._support: float | None = None

    def levels(self) -> tuple[float | None, float | None]:
        return self._resistance, self._support

    def update(self, high: float, low: float) -> None:
        ph_raw = None
        pl_raw = None
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) >= self.left + self.right + 1:
            highs = list(self._highs)
            lows = list(self._lows)
            center_idx = len(highs) - 1 - self.right
            start = center_idx - self.left
            end = center_idx + self.right + 1
            center_high = highs[center_idx]
            center_low = lows[center_idx]
            if center_high == max(highs[start:end]):
                ph_raw = center_high
            if center_low == min(lows[start:end]):
                pl_raw = center_low

        if self._ph_raw_prev is not None:
            self._resistance = self._ph_raw_prev
        if self._pl_raw_prev is not None:
            self._support = self._pl_raw_prev

        self._ph_raw_prev = ph_raw
        self._pl_raw_prev = pl_raw

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._ph_raw_prev = None
        self._pl_raw_prev = None
        self._resistance = None
        self._support = None


class SmaPivotVolumeBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 1.0
    left_bars: PositiveInt = 15
    right_bars: PositiveInt = 15
    distance_threshold: PositiveFloat = 0.01
    fill_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaPivotVolumeBracket(Strategy):
    """SMA, pivot S/R, and rising volume filtered bracket entries.

    FMZ index 3233 (Advanced-Entry-Strategy-based-on-Moving-Average-Support-Resistance-and-Volume.md).
    Long/short when price clears SMA and pivot support with rising volume and
    resistance distance; percent stop refreshed each bar from close. Source
    ``period: 1d``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The source ``stop_loss_pct`` level is re-anchored to every bar close, so
    the added ``fill_stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    fill_stop_loss_pct loss exit and exit latch.
    Changelog 2026-08-14: stop tracks Pine ``strategy.exit`` (recomputed every bar).
    """

    def __init__(self, config: SmaPivotVolumeBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if not 0.1 <= config.fill_stop_loss_pct < 100:
            raise ValueError("fill_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._pivots = _PivotBandTracker(int(config.left_bars), int(config.right_bars))
        self._prev_close: float | None = None
        self._prev_volume = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        fill_stop = in_position and self._fill_stop_hit(high, low, is_long=is_long)
        if self._exit_pending or fill_stop:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        long_entry, short_entry = signals
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        long_stop = close * (1.0 - stop_pct)
        short_stop = close * (1.0 + stop_pct)

        if is_long and low <= long_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short and high >= short_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if long_entry:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_entry:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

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
        return False

    def _fill_stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.fill_stop_loss_pct)
        # Scaled by 100 to avoid float misses exactly at the boundary.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = float(bar.volume)
        self._sma.update_raw(close)
        self._pivots.update(high, low)
        if not self._sma.initialized or self._prev_close is None:
            self._prev_close = close
            self._prev_volume = volume
            return None

        resistance, support = self._pivots.levels()
        if resistance is None or support is None:
            self._prev_close = close
            self._prev_volume = volume
            return None

        sma = self._sma.value
        volume_increase = volume > self._prev_volume
        distance = abs(close - resistance)
        long_entry = (
            close > self._prev_close
            and self._prev_close > sma
            and close > sma
            and close > support
            and self._prev_close > support
            and distance > float(self.config.distance_threshold)
            and volume_increase
        )
        short_entry = (
            close < self._prev_close
            and self._prev_close < sma
            and close < sma
            and close < support
            and self._prev_close < support
            and distance > float(self.config.distance_threshold)
            and volume_increase
        )

        self._prev_close = close
        self._prev_volume = volume
        if not trade:
            return None
        return long_entry, short_entry

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._sma.reset()
        self._pivots.reset()
        self._prev_close = None
        self._prev_volume = 0.0
        self._exit_pending = False
        self._deferred_entry = None
