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


class OptimizedTrendTrackerSignal:
    """Calculate the FMZ OTT VAR support line and its delayed cross signals."""

    def __init__(self, length: int, percent: float) -> None:
        if length < 1:
            raise ValueError("length must be at least 1")
        if percent < 0:
            raise ValueError("percent must be non-negative")
        self.length = length
        self.percent = percent
        self._closes: deque[float] = deque(maxlen=10)
        self._up_moves: deque[float] = deque(maxlen=9)
        self._down_moves: deque[float] = deque(maxlen=9)
        self._var = 0.0
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1
        self._mavgs: deque[float] = deque(maxlen=2)
        self._otts: deque[float] = deque(maxlen=4)

    def update(self, close: float) -> int:
        """Advance one closed bar and return 1 for buy, -1 for sell, or 0."""
        previous_close = self._closes[-1] if self._closes else None
        up_move = max(close - previous_close, 0.0) if previous_close is not None else 0.0
        down_move = max(previous_close - close, 0.0) if previous_close is not None else 0.0
        self._up_moves.append(up_move)
        self._down_moves.append(down_move)

        up_sum = sum(self._up_moves)
        down_sum = sum(self._down_moves)
        denominator = up_sum + down_sum
        cmo = (
            (up_sum - down_sum) / denominator
            if len(self._up_moves) == self._up_moves.maxlen and denominator
            else 0.0
        )
        alpha = 2.0 / (self.length + 1.0)
        weight = alpha * abs(cmo)
        self._var = weight * close + (1.0 - weight) * self._var
        mavg = self._var

        difference = mavg * self.percent * 0.01
        raw_long_stop = mavg - difference
        raw_short_stop = mavg + difference
        previous_long_stop = self._long_stop if self._long_stop is not None else raw_long_stop
        previous_short_stop = self._short_stop if self._short_stop is not None else raw_short_stop
        long_stop = max(raw_long_stop, previous_long_stop) if mavg > previous_long_stop else raw_long_stop
        short_stop = min(raw_short_stop, previous_short_stop) if mavg < previous_short_stop else raw_short_stop

        if self._direction == -1 and mavg > previous_short_stop:
            self._direction = 1
        elif self._direction == 1 and mavg < previous_long_stop:
            self._direction = -1
        trailing_stop = long_stop if self._direction == 1 else short_stop
        if mavg > trailing_stop:
            ott = trailing_stop * (200.0 + self.percent) / 200.0
        else:
            ott = trailing_stop * (200.0 - self.percent) / 200.0

        signal = 0
        if len(self._mavgs) >= 1 and len(self._otts) >= 3:
            current_above = mavg > self._otts[-2]
            previous_above = self._mavgs[-1] > self._otts[-3]
            if current_above and not previous_above:
                signal = 1
            elif not current_above and previous_above:
                signal = -1

        self._long_stop = long_stop
        self._short_stop = short_stop
        self._mavgs.append(mavg)
        self._otts.append(ott)
        self._closes.append(close)
        return signal

    @property
    def value(self) -> float | None:
        """Return the latest OTT value, or None before the first update."""
        return self._otts[-1] if self._otts else None

    def reset(self) -> None:
        self._closes.clear()
        self._up_moves.clear()
        self._down_moves.clear()
        self._var = 0.0
        self._long_stop = None
        self._short_stop = None
        self._direction = 1
        self._mavgs.clear()
        self._otts.clear()


STRATEGY_SLUG = "optimized-trend-tracker"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class OptimizedTrendTrackerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 2
    percent: float = 1.4
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OptimizedTrendTracker(Strategy):
    """FMZ Optimized Trend Tracker long/short reversal strategy.

    The close-based VAR support line crosses the OTT line delayed by two bars.
    A buy cross opens or reverses long, while a sell cross opens or reverses short.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: OptimizedTrendTrackerConfig) -> None:
        super().__init__(config)
        if config.percent < 0:
            raise ValueError("percent must be non-negative")
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = OptimizedTrendTrackerSignal(int(config.length), float(config.percent))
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
            self._signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not (long_sig or short_sig) or self._has_pending():
            return

        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        signal = self._signal.update(bar.close.as_double())
        if not trade:
            return False, False
        return signal == 1, signal == -1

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._signal.reset()
