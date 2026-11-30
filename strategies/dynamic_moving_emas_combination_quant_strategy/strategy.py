from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import ceil
from typing import Sequence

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


STRATEGY_SLUG = "dynamic-moving-emas-combination-quant-strategy"


@dataclass(frozen=True)
class EmaStackSignals:
    """Return structure for one completed bar's entry and exit signals."""

    long_entry: bool
    short_entry: bool
    long_exit: bool
    short_exit: bool


def evaluate_ema_stack_signals(
    *,
    close: float,
    high: float,
    low: float,
    prior_highs: Sequence[float],
    prior_lows: Sequence[float],
    current_emas: Sequence[float],
    previous_emas: Sequence[float] | None,
) -> EmaStackSignals:
    """Evaluate the FMZ conditions without depending on engine state.

    ``prior_highs`` and ``prior_lows`` are ordered from oldest to newest and
    contain the six completed bars immediately before the current bar.
    """

    if len(current_emas) != 8:
        raise ValueError("current_emas must contain exactly eight values")

    history_ready = len(prior_highs) >= 6 and len(prior_lows) >= 6
    ema_bull_stack = close > current_emas[0] and all(
        faster > slower for faster, slower in zip(current_emas, current_emas[1:])
    )
    ema_bear_stack = close < current_emas[0] and all(
        faster < slower for faster, slower in zip(current_emas, current_emas[1:])
    )

    long_entry = history_ready and ema_bull_stack and (
        close > prior_highs[-1]
        and prior_highs[-1] > prior_highs[-2]
        and close > prior_highs[-3]
        and close > prior_highs[-4]
        and close > prior_highs[-5]
        and prior_highs[-5] > prior_highs[-6]
    )
    short_entry = history_ready and ema_bear_stack and (
        close < prior_lows[-1]
        and prior_lows[-1] < prior_lows[-2]
        and close < prior_lows[-3]
        and close < prior_lows[-4]
        and close < prior_lows[-5]
        and prior_lows[-5] < prior_lows[-6]
    )

    fast_emas = current_emas[:4]
    long_trend_exit = all(
        faster < slower for faster, slower in zip(fast_emas, fast_emas[1:])
    )
    short_trend_exit = all(
        faster > slower for faster, slower in zip(fast_emas, fast_emas[1:])
    )

    long_cross_exit = False
    short_cross_exit = False
    if previous_emas is not None and len(previous_emas) == 8 and history_ready:
        previous_low = prior_lows[-1]
        previous_high = prior_highs[-1]
        long_cross_exit = all(
            low < ema and previous_low >= previous_ema
            for ema, previous_ema in zip(fast_emas, previous_emas[:4])
        )
        short_cross_exit = all(
            high > ema and previous_high <= previous_ema
            for ema, previous_ema in zip(fast_emas, previous_emas[:4])
        )

    return EmaStackSignals(
        long_entry=long_entry,
        short_entry=short_entry,
        long_exit=long_trend_exit or long_cross_exit,
        short_exit=short_trend_exit or short_cross_exit,
    )


class DynamicMovingEmasCombinationQuantStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    length_1: PositiveInt = 3
    length_2: PositiveInt = 15
    length_3: PositiveInt = 19
    length_4: PositiveInt = 50
    length_5: PositiveInt = 100
    length_6: PositiveInt = 150
    length_7: PositiveInt = 171
    length_8: PositiveInt = 172
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 8
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DynamicMovingEmasCombinationQuantStrategy(Strategy):
    """Eight-EMA trend stack with breakout entries and reversal exits.

    This ports FMZ strategy 439624 on one-hour bars. It preserves the eight
    source EMA defaults, the six-bar high/low breakout checks, opposite-signal
    reversals, and both exit forms. The source has no stop loss or take profit.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the former balance-based
    ``notional_fraction`` is replaced by ``order_fraction``). An opposite entry
    closes reduce-only first and defers the new entry to ``on_position_closed``,
    which opens only when flat with no pending orders. An added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicMovingEmasCombinationQuantStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._periods = (
            int(config.length_1),
            int(config.length_2),
            int(config.length_3),
            int(config.length_4),
            int(config.length_5),
            int(config.length_6),
            int(config.length_7),
            int(config.length_8),
        )
        self._emas = self._new_emas()
        self._previous_emas: tuple[float, ...] | None = None
        self._prior_highs: deque[float] = deque(maxlen=6)
        self._prior_lows: deque[float] = deque(maxlen=6)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_emas(self) -> tuple[ExponentialMovingAverage, ...]:
        return tuple(ExponentialMovingAverage(period) for period in self._periods)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        required_days = ceil(max(self._periods) / 24) + 1
        warmup_days = max(int(self.config.warmup_days), required_days)
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        # An opposite entry reverses the position before position-specific exits.
        if signals.long_entry and not is_long:
            self._reverse_or_enter(OrderSide.BUY, close, in_position=is_short)
            return
        if signals.short_entry and not is_short:
            self._reverse_or_enter(OrderSide.SELL, close, in_position=is_long)
            return

        if is_long and signals.long_exit:
            self._flatten()
        elif is_short and signals.short_exit:
            self._flatten()

    def _reverse_or_enter(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self._flatten()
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

    def _advance(self, bar: Bar, *, trade: bool) -> EmaStackSignals | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        for ema in self._emas:
            ema.update_raw(close)

        signals: EmaStackSignals | None = None
        if all(ema.initialized for ema in self._emas):
            current_emas = tuple(float(ema.value) for ema in self._emas)
            signals = evaluate_ema_stack_signals(
                close=close,
                high=high,
                low=low,
                prior_highs=self._prior_highs,
                prior_lows=self._prior_lows,
                current_emas=current_emas,
                previous_emas=self._previous_emas,
            )
            self._previous_emas = current_emas

        self._prior_highs.append(high)
        self._prior_lows.append(low)
        return signals if trade else None

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._emas = self._new_emas()
        self._previous_emas = None
        self._prior_highs.clear()
        self._prior_lows.clear()
