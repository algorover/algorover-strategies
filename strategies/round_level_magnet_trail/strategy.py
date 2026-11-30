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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "round-level-magnet-trail"


class RoundLevelMagnetTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    round_level_ticks: PositiveInt = 500
    dist_ticks: PositiveInt = 100
    trail_ticks: PositiveInt = 20
    touch_lookback: PositiveInt = 10
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RoundLevelMagnetTrail(Strategy):
    """Round-number magnet entries with tick trail exit.

    FMZ index 3046 (Round-Number-Tracking-Strategy.md). Executable Pine derives a
    round level from ``close[1]`` and ``syminfo.mintick`` with 500-tick grid; long
    when close is within 100 ticks above the level and ``lowest(low,10)`` stayed
    above it; short symmetric below. ``strategy.exit`` ``trail_points=20`` mapped
    to price increment ticks. Backtest header ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Changelog:
    - 2026-08-13: use round level from ``close[1]`` on the signal bar (was one bar stale).
    - 2026-09-26: Strategy Refactor V3. Every opening order goes through the shared managed
      capital-fraction decision with the Runtime exposure snapshot (replacing the
      account-balance ``notional_fraction``). A signal against an open position closes
      reduce-only first and opens only in ``on_position_closed`` once flat with nothing
      pending (the port could submit the new side while the old one was still open). The
      tick trail stop cancels open orders and closes reduce-only through a latch that holds
      (no entries) until flat with nothing pending; after a restart without trail state the
      trail restarts from the actual average entry, and a net position without a strategy
      position record is closed.
    """

    def __init__(self, config: RoundLevelMagnetTrailConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.touch_lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._prev_close: float | None = None
        self._round_level = 0.0
        self._stop_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float, float] | None = None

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
            self._advance(data, track_extremes=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._prev_close is None:
            self._advance(bar, track_extremes=True)
            return
        self._advance(bar, track_extremes=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        tick = self.instrument.price_increment.as_double()
        if tick <= 0.0:
            return
        dist = float(self.config.dist_ticks) * tick
        trail = float(self.config.trail_ticks) * tick
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if not self._exit_pending and self._has_pending():
            return
        exit_hit = False
        if in_position and not self._exit_pending:
            exit_hit = self._trail_hit(high, low, trail, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        round_level = self._round_level
        if round_level <= 0.0 or self._has_pending():
            return

        dist_to_level = close - round_level
        min_low = min(self._lows) if self._lows else low
        max_high = max(self._highs) if self._highs else high

        long_sig = dist_to_level > 0.0 and abs(dist_to_level) <= dist and min_low > round_level
        short_sig = dist_to_level < 0.0 and abs(dist_to_level) <= dist and max_high < round_level

        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, high, low, trail)
            else:
                self._open(OrderSide.BUY, close, high, low, trail)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, high, low, trail)
            else:
                self._open(OrderSide.SELL, close, high, low, trail)

    def _trail_hit(self, high: float, low: float, trail: float, *, is_long: bool) -> bool:
        """Ratchet the source tick trail; True when the completed bar crossed it."""
        if self._stop_price <= 0.0:
            # Restart without trail state: restart the trail from the actual average entry.
            entry = self._average_entry()
            if entry is None:
                return True
            if is_long:
                self._trail_peak = entry
                self._stop_price = entry - trail
            else:
                self._trail_trough = entry
                self._stop_price = entry + trail
        if is_long:
            self._trail_peak = max(self._trail_peak, high)
            self._stop_price = max(self._stop_price, self._trail_peak - trail)
            return low <= self._stop_price
        self._trail_trough = min(self._trail_trough if self._trail_trough else low, low)
        self._stop_price = min(self._stop_price, self._trail_trough + trail)
        return high >= self._stop_price

    def _advance(self, bar: Bar, *, track_extremes: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if track_extremes:
            self._lows.append(low)
            self._highs.append(high)
        if self.instrument is not None and self._prev_close is not None:
            tick = self.instrument.price_increment.as_double()
            if tick > 0.0:
                r_delim = 1.0 / tick
                int_round = int(self._prev_close * r_delim)
                level_ticks = int(self.config.round_level_ticks)
                remainder = int_round % level_ticks
                to_round = level_ticks if remainder >= level_ticks // 2 else 0
                self._round_level = (int_round - remainder + to_round) / r_delim
        self._prev_close = close

    def _reset_trail(self) -> None:
        self._stop_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0

    def _open(self, side: OrderSide, price: float, high: float, low: float, trail: float) -> bool:
        """Size and submit one entry; the source trail starts from the entry bar."""
        self._reset_trail()
        if not self._enter(side, price):
            return False
        if side == OrderSide.BUY:
            self._trail_peak = high
            self._stop_price = high - trail
        else:
            self._trail_trough = low
            self._stop_price = low + trail
        return True

    def _flip(self, side: OrderSide, price: float, high: float, low: float, trail: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price, high, low, trail)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_trail()
        if self._deferred_entry is None:
            return
        deferred = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*deferred)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _average_entry(self) -> float | None:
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
        self._reset_trail()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._lows.clear()
        self._highs.clear()
        self._prev_close = None
        self._round_level = 0.0
        self._stop_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0
        self._exit_pending = False
        self._deferred_entry = None
