from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "moving-stop-loss-tracking"


class MovingStopLossTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_ticks: PositiveInt = 400
    period_k: PositiveInt = 13
    period_d: PositiveInt = 3
    smooth_k: PositiveInt = 4
    enable_stoploss_mechanism: bool = True
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


@dataclass(frozen=True)
class _BarSignal:
    """Signal values produced after one completed bar.

    The return structure is ``(go_long, go_short, pivot_low, pivot_high)`` in
    field order. Pivot prices are present only on their confirmation bar.
    """

    go_long: bool
    go_short: bool
    pivot_low: float | None
    pivot_high: float | None


class MovingStopLossTracking(Strategy):
    """Stochastic crossover entries with confirmed-pivot stop tracking.

    FMZ 437543 uses daily bars, a 13-period raw stochastic, a 4-period K
    average, and a 3-period D average. Long and short stops begin at the latest
    confirmed 1-left/1-right pivot, constrained by the signal bar extreme.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A reversal closes the open side reduce-only
    first and opens only in ``on_position_closed`` once flat with nothing pending. The
    existing pivot stop and take profit are kept; stop/take-profit exits latch until flat
    with nothing pending. A position without recorded stop state (e.g. after a restart)
    or without a strategy position record is closed through the same latch because the
    pivot stop has no preset distance to rebuild from.
    """

    def __init__(self, config: MovingStopLossTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.period_k))
        self._lows: deque[float] = deque(maxlen=int(config.period_k))
        self._pivot_highs: deque[float] = deque(maxlen=3)
        self._pivot_lows: deque[float] = deque(maxlen=3)
        self._k_average = SimpleMovingAverage(int(config.smooth_k))
        self._d_average = SimpleMovingAverage(int(config.period_d))
        self._previous_k: float | None = None
        self._previous_d: float | None = None
        self._latest_pivot_low: float | None = None
        self._latest_pivot_high: float | None = None
        self._stop_long: float | None = None
        self._stop_short: float | None = None
        self._take_profit_price: float | None = None
        self._was_long = False
        self._was_short = False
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_hit = in_position and self._exit_hit(high, low, is_long=is_long, is_short=is_short)
        if exit_hit:
            self._take_profit_price = None
            is_long = False
            is_short = False

        signal = self._advance(bar)

        # Pine updates the entry stop before issuing the entry on the same bar.
        if signal.go_long:
            pivot = self._latest_pivot_low
            self._stop_long = low if pivot is None else min(low, pivot)
        if signal.go_short:
            pivot = self._latest_pivot_high
            self._stop_short = high if pivot is None else max(high, pivot)

        if (
            is_long
            and self._was_long
            and signal.pivot_low is not None
            and not signal.go_long
            and self.config.enable_stoploss_mechanism
        ):
            self._stop_long = signal.pivot_low
        if (
            is_short
            and self._was_short
            and signal.pivot_high is not None
            and not signal.go_short
            and self.config.enable_stoploss_mechanism
        ):
            self._stop_short = signal.pivot_high

        self._was_long = is_long
        self._was_short = is_short

        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if not self._has_pending():
            if signal.go_long and not is_long:
                self._prepare_take_profit(close, is_long=True)
                if is_short:
                    self._flip(OrderSide.BUY, close)
                else:
                    self._enter(OrderSide.BUY, close)
            elif signal.go_short and not is_short:
                self._prepare_take_profit(close, is_long=False)
                if is_long:
                    self._flip(OrderSide.SELL, close)
                else:
                    self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> _BarSignal:
        return self._advance_values(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _advance_values(self, *, high: float, low: float, close: float) -> _BarSignal:
        self._highs.append(high)
        self._lows.append(low)
        self._pivot_highs.append(high)
        self._pivot_lows.append(low)

        pivot_low = None
        pivot_high = None
        if len(self._pivot_lows) == 3:
            left, middle, right = self._pivot_lows
            if middle < left and middle < right:
                pivot_low = middle
                self._latest_pivot_low = middle
        if len(self._pivot_highs) == 3:
            left, middle, right = self._pivot_highs
            if middle > left and middle > right:
                pivot_high = middle
                self._latest_pivot_high = middle

        go_long = False
        go_short = False
        if len(self._highs) == int(self.config.period_k):
            highest = max(self._highs)
            lowest = min(self._lows)
            raw_k = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._k_average.update_raw(raw_k)
            if self._k_average.initialized:
                current_k = float(self._k_average.value)
                self._d_average.update_raw(current_k)
                if self._d_average.initialized:
                    current_d = float(self._d_average.value)
                    go_long, go_short = self._cross_signals(
                        self._previous_k,
                        self._previous_d,
                        current_k,
                        current_d,
                    )
                    self._previous_k = current_k
                    self._previous_d = current_d

        return _BarSignal(go_long, go_short, pivot_low, pivot_high)

    @staticmethod
    def _cross_signals(
        previous_k: float | None,
        previous_d: float | None,
        current_k: float,
        current_d: float,
    ) -> tuple[bool, bool]:
        """Return ``(go_long, go_short)`` using Pine crossover semantics."""
        if previous_k is None or previous_d is None:
            return False, False
        go_long = previous_k <= previous_d and current_k > current_d and current_k < 80.0
        go_short = previous_k >= previous_d and current_k < current_d and current_k > 20.0
        return go_long, go_short

    def _prepare_take_profit(self, close: float, *, is_long: bool) -> None:
        assert self.instrument is not None
        distance = int(self.config.take_profit_ticks) * self.instrument.price_increment.as_double()
        self._take_profit_price = close + distance if is_long else close - distance

    def _exit_hit(self, high: float, low: float, *, is_long: bool, is_short: bool) -> bool:
        if not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            if self._stop_long is None:
                # No recorded pivot stop (e.g. restart): close instead of holding unprotected.
                return True
            stop_hit = low <= self._stop_long
            profit_hit = self._take_profit_price is not None and high >= self._take_profit_price
            return stop_hit or profit_hit
        if is_short:
            if self._stop_short is None:
                return True
            stop_hit = high >= self._stop_short
            profit_hit = self._take_profit_price is not None and low <= self._take_profit_price
            return stop_hit or profit_hit
        return False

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
        return False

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
        self._highs.clear()
        self._lows.clear()
        self._pivot_highs.clear()
        self._pivot_lows.clear()
        self._k_average.reset()
        self._d_average.reset()
        self._previous_k = None
        self._previous_d = None
        self._latest_pivot_low = None
        self._latest_pivot_high = None
        self._stop_long = None
        self._stop_short = None
        self._take_profit_price = None
        self._was_long = False
        self._was_short = False
        self._exit_pending = False
        self._deferred_entry = None
