from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import cos, sqrt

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


STRATEGY_SLUG = "reversal-breakout-bandpass-combo-strategy"

def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return the Pine-compatible stochastic value for one completed bar."""
    if not highs or len(highs) != len(lows):
        return None
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    """Return the persistent 123 Reversal state from the FMZ Pine function."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def bandpass_coefficients(length: int, delta: float) -> tuple[float, float]:
    """Return ``(beta, alpha)`` using the source's explicit 3.14 constant."""
    beta = cos(3.14 * (360.0 / length) / 180.0)
    gamma = 1.0 / cos(3.14 * (720.0 * delta / length) / 180.0)
    radicand = gamma * gamma - 1.0
    if radicand < 0.0:
        raise ValueError("bandpass parameters produce a non-real alpha")
    alpha = gamma - sqrt(radicand)
    return beta, alpha


def bandpass_value(
    current_price: float,
    price_two_bars_ago: float,
    previous: float,
    previous_two: float,
    *,
    beta: float,
    alpha: float,
) -> float:
    """Advance the recursive bandpass series by one completed bar."""
    return (
        0.5 * (1.0 - alpha) * (current_price - price_two_bars_ago)
        + beta * (1.0 + alpha) * previous
        - alpha * previous_two
    )


def combined_signal(reversal: int, bandpass: int, *, trade_reverse: bool) -> int:
    """Return 1, -1, or 0 after applying the source's AND and reverse rules."""
    signal = 0
    if reversal == 1 and bandpass == 1:
        signal = 1
    elif reversal == -1 and bandpass == -1:
        signal = -1
    if trade_reverse and signal != 0:
        return -signal
    return signal


class ReversalBreakoutBandpassComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_stoch_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    bandpass_length: PositiveInt = 20
    bandpass_delta: PositiveFloat = 0.5
    bandpass_trigger: float = 0.0
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ReversalBreakoutBandpassCombo(Strategy):
    """123 Reversal and recursive Bandpass Filter combo from FMZ 440685.

    Both persistent factor states must agree. A disagreement produces a neutral
    signal and closes the position. The source has no stop-loss or take-profit.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. A reversal closes the open position reduce-only
    first; the new side is deferred to ``on_position_closed`` and opens only once flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, flat/pending-guarded
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: ReversalBreakoutBandpassComboConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.reversal_stoch_period), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._prices: deque[float] = deque(maxlen=3)
        self._bandpass: deque[float] = deque(maxlen=2)
        self._reversal_state = 0
        self._bandpass_state = 0
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self._exit_pending = False
        self._stopping = False
        self._beta, self._alpha = bandpass_coefficients(
            int(config.bandpass_length),
            float(config.bandpass_delta),
        )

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

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        """Advance both factors and return the current combined signal."""
        close = bar.close.as_double()
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(close)

        self._prices.append((bar.high.as_double() + bar.low.as_double()) / 2.0)
        if len(self._prices) == 3:
            prior = self._bandpass[-1] if self._bandpass else 0.0
            prior_two = self._bandpass[-2] if len(self._bandpass) == 2 else 0.0
            current_bandpass = bandpass_value(
                self._prices[-1],
                self._prices[-3],
                prior,
                prior_two,
                beta=self._beta,
                alpha=self._alpha,
            )
            self._bandpass.append(current_bandpass)
            self._bandpass_state = (
                1 if current_bandpass > float(self.config.bandpass_trigger) else -1
            )

        stoch_period = int(self.config.reversal_stoch_period)
        if len(self._highs) >= stoch_period:
            raw = stochastic_value(close, tuple(self._highs), tuple(self._lows))
            if raw is not None:
                self._raw_stoch.append(raw)
            if len(self._raw_stoch) == int(self.config.stochastic_k_smoothing):
                fast = sum(self._raw_stoch) / len(self._raw_stoch)
                self._fast_stoch.append(fast)
            if len(self._fast_stoch) == int(self.config.stochastic_d_period):
                self._reversal_state = reversal123_state(
                    (self._closes[-3], self._closes[-2], self._closes[-1]),
                    fast=self._fast_stoch[-1],
                    slow=sum(self._fast_stoch) / len(self._fast_stoch),
                    level=float(self.config.stochastic_level),
                    previous=self._reversal_state,
                )

        signal = combined_signal(
            self._reversal_state,
            self._bandpass_state,
            trade_reverse=self.config.trade_reverse,
        )
        if trade:
            self._trade(signal, bar)
        return signal

    def _trade(self, desired: int, bar: Bar) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry_side = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if self._has_pending():
            return
        self._rebalance(desired, bar.close.as_double())

    def _rebalance(self, desired: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if desired == 1:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif desired == -1:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position; the new side opens only once flat."""
        self._pending_entry_side = side
        self._pending_entry_price = price
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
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

    def on_position_closed(self, event) -> None:
        """Submit a deferred reversal only after the prior position is flat."""
        if self._stopping or self._pending_entry_side is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        self._pending_entry_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._pending_entry_price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry_side = None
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
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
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

    def on_stop(self) -> None:
        self._stopping = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._prices.clear()
        self._bandpass.clear()
        self._reversal_state = 0
        self._bandpass_state = 0
        self._pending_entry_side = None
        self._exit_pending = False
        self._stopping = False
