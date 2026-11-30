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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kst-ema-momentum-trend-following"


class KstEmaMomentumTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    roc_length_1: PositiveInt = 10
    roc_length_2: PositiveInt = 15
    roc_length_3: PositiveInt = 20
    roc_length_4: PositiveInt = 30
    sma_length_1: PositiveInt = 10
    sma_length_2: PositiveInt = 10
    sma_length_3: PositiveInt = 10
    sma_length_4: PositiveInt = 15
    signal_length: PositiveInt = 9
    ema_length: PositiveInt = 50
    long_trail_pct: PositiveFloat = 1.0
    short_trail_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


@dataclass(frozen=True)
class _Signal:
    kst: float | None
    signal: float | None
    ema: float
    buy: bool
    sell: bool


def _signal_from_values(
    previous_delta: float | None,
    delta: float | None,
    kst: float | None,
    close: float,
    ema: float,
) -> tuple[bool, bool]:
    if previous_delta is None or delta is None or kst is None:
        return False, False
    buy = previous_delta <= 0.0 < delta and kst < 0.0 and close > ema
    sell = previous_delta >= 0.0 > delta and kst > 0.0 and close < ema
    return buy, sell


class _KstEmaCalculator:
    """Calculate Pine-compatible ROC, SMA, KST signal, and close EMA values."""

    def __init__(self, config: KstEmaMomentumTrendFollowingConfig) -> None:
        self._roc_lengths = (
            int(config.roc_length_1),
            int(config.roc_length_2),
            int(config.roc_length_3),
            int(config.roc_length_4),
        )
        self._sma_lengths = (
            int(config.sma_length_1),
            int(config.sma_length_2),
            int(config.sma_length_3),
            int(config.sma_length_4),
        )
        self._closes: deque[float] = deque(maxlen=max(self._roc_lengths) + 1)
        self._roc_windows = [
            deque(maxlen=length) for length in self._sma_lengths
        ]
        self._kst_window: deque[float] = deque(maxlen=int(config.signal_length))
        self._ema_alpha = 2.0 / (int(config.ema_length) + 1.0)
        self._ema: float | None = None
        self._previous_delta: float | None = None

    def update(self, close: float) -> _Signal:
        self._ema = close if self._ema is None else (
            self._ema_alpha * close + (1.0 - self._ema_alpha) * self._ema
        )
        self._closes.append(close)

        smoothed: list[float | None] = []
        closes = list(self._closes)
        for roc_length, sma_length, window in zip(
            self._roc_lengths,
            self._sma_lengths,
            self._roc_windows,
        ):
            if len(closes) <= roc_length:
                smoothed.append(None)
                continue
            base = closes[-(roc_length + 1)]
            roc = 0.0 if base == 0.0 else 100.0 * (close - base) / base
            window.append(roc)
            smoothed.append(sum(window) / sma_length if len(window) == sma_length else None)

        kst: float | None = None
        signal: float | None = None
        delta: float | None = None
        if all(value is not None for value in smoothed):
            values = [float(value) for value in smoothed]
            kst = values[0] + 2.0 * values[1] + 3.0 * values[2] + 4.0 * values[3]
            self._kst_window.append(kst)
            if len(self._kst_window) == self._kst_window.maxlen:
                signal = sum(self._kst_window) / len(self._kst_window)
                delta = kst - signal

        buy, sell = _signal_from_values(
            self._previous_delta,
            delta,
            kst,
            close,
            self._ema,
        )
        if delta is not None:
            self._previous_delta = delta
        return _Signal(kst=kst, signal=signal, ema=self._ema, buy=buy, sell=sell)

    def reset(self) -> None:
        self._closes.clear()
        for window in self._roc_windows:
            window.clear()
        self._kst_window.clear()
        self._ema = None
        self._previous_delta = None


class KstEmaMomentumTrendFollowing(Strategy):
    """Daily KST and EMA trend strategy with close-updated trailing stops.

    The four smoothed rate-of-change components use weights 1, 2, 3, and 4.
    A negative KST bullish crossover opens or reverses long above the EMA. A
    positive KST bearish crossover opens or reverses short below the EMA.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` 1.0 maps to ``order_fraction``
    1.0 at venue leverage 1 with envelope 1.0, so new entries are rejected while current
    equity is below initial capital). An opposite crossover closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The source close-updated trailing stops are the
    loss exit; a trailing-stop hit latches (cancel open orders, keep closing reduce-only)
    until flat with nothing pending. After a restart with an open position and no
    recorded stop, the trailing stop is rebuilt from the actual average entry price
    (``avg_px_open``); a position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart stop rebuild and exit latch.
    """

    def __init__(self, config: KstEmaMomentumTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.long_trail_pct < 100 or not 0.1 <= config.short_trail_pct < 100:
            raise ValueError("trail percentages must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._calculator = _KstEmaCalculator(config)
        self._long_stop = 0.0
        self._short_stop = 0.0
        self._entry_submitted = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        warmup_start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=warmup_start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._calculator.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._entry_submitted = False
        if (
            in_position
            and not self._entry_submitted
            and self._long_stop == 0.0
            and self._short_stop == 0.0
        ):
            # Restart without recorded trailing-stop state: rebuild from the actual fill.
            self._restore_stop(is_long)

        stop_hit = (is_long and self._long_stop > 0.0 and low <= self._long_stop) or (
            is_short and self._short_stop > 0.0 and high >= self._short_stop
        )
        result = self._calculator.update(close)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or stop_hit:
            self._reset_stops()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if not self._has_pending():
            side = None
            if result.buy and not is_long:
                side = OrderSide.BUY
            elif result.sell and not is_short:
                side = OrderSide.SELL
            if side is not None:
                self._reset_stops()
                if in_position:
                    # Close the opposite position first; open only once actually flat.
                    self._deferred_entry = (side, close)
                    self.close_all_positions(trade_id, reduce_only=True)
                else:
                    self._enter(side, close)
                is_long = is_short = False

        if is_long:
            candidate = close * (1.0 - float(self.config.long_trail_pct) / 100.0)
            self._long_stop = max(candidate, self._long_stop)
        elif is_short:
            candidate = close * (1.0 + float(self.config.short_trail_pct) / 100.0)
            self._short_stop = candidate if self._short_stop == 0.0 else min(candidate, self._short_stop)
        else:
            self._reset_stops()

    def _restore_stop(self, is_long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        if is_long:
            self._long_stop = entry * (1.0 - float(self.config.long_trail_pct) / 100.0)
        else:
            self._short_stop = entry * (1.0 + float(self.config.short_trail_pct) / 100.0)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._entry_submitted = True
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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

    def _reset_stops(self) -> None:
        self._long_stop = 0.0
        self._short_stop = 0.0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._entry_submitted = False
        self._exit_pending = False
        self._deferred_entry = None
        self._calculator.reset()
        self._reset_stops()
