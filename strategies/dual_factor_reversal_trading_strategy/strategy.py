from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "dual-factor-reversal-trading-strategy"


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return the Pine-style stochastic value for one completed bar."""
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
    """Return 1, -1, or the prior sticky state used by the FMZ script."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


class ExtractingTrendTracker:
    """Track the recursive Extracting The Trend band-pass stance."""

    def __init__(self, *, length: int, delta: float, trigger: float) -> None:
        angle = math.pi * (720.0 * delta / length) / 180.0
        cosine = math.cos(angle)
        if cosine <= 0.0:
            raise ValueError("ett_delta and ett_length produce an unsupported filter angle")
        gamma = 1.0 / cosine
        radical = (gamma * gamma) - 1.0
        if radical < 0.0:
            raise ValueError("ett_delta and ett_length produce an invalid filter coefficient")
        self.length = length
        self.trigger = trigger
        self.beta = math.cos(math.pi * (360.0 / length) / 180.0)
        self.alpha = gamma - math.sqrt(radical)
        self.position = 0
        self._prices: deque[float] = deque(maxlen=3)
        self._filters: deque[float] = deque(maxlen=2 * length)

    @property
    def ready(self) -> bool:
        return len(self._filters) >= 2 * self.length

    def update(self, price: float) -> int:
        """Consume one HL2 price and return the current sticky trend stance."""
        self._prices.append(price)
        if len(self._prices) < 3:
            return self.position
        price_two_bars_ago = self._prices[0]
        previous = self._filters[-1] if self._filters else 0.0
        previous_two = self._filters[-2] if len(self._filters) >= 2 else 0.0
        filtered = (
            0.5 * (1.0 - self.alpha) * (price - price_two_bars_ago)
            + self.beta * (1.0 + self.alpha) * previous
            - self.alpha * previous_two
        )
        self._filters.append(filtered)
        if not self.ready:
            return self.position
        mean = sum(self._filters) / len(self._filters)
        if mean > self.trigger:
            self.position = 1
        elif mean < self.trigger:
            self.position = -1
        return self.position

    def reset(self) -> None:
        self.position = 0
        self._prices.clear()
        self._filters.clear()


class DualFactorReversalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    ett_length: PositiveInt = 20
    ett_delta: PositiveFloat = 0.5
    ett_trigger: float = 0.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DualFactorReversalStrategy(Strategy):
    """Combine the sticky 123 Reversal and ETT stances from FMZ 436791.

    Strategy Refactor V3 (2026-09-25): every opening order is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current equity, gross
    position and reserved opening orders). An opposite stance closes the open position reduce-only first; the new side opens only in
    ``on_position_closed`` once the account is flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualFactorReversalStrategyConfig) -> None:
        super().__init__(config)
        if config.level >= 100.0:
            raise ValueError("level must be less than 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        history = max(int(config.reversal_length), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.d_length))
        self._reversal_position = 0
        self._trend = ExtractingTrendTracker(
            length=int(config.ett_length),
            delta=float(config.ett_delta),
            trigger=float(config.ett_trigger),
        )
        self._executed_signal = 0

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
        exiting = self._risk_exit_active(bar)
        self._advance(bar, trade=not exiting)

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        """Advance both indicators and return the final stance without implicit trading."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        trend_position = self._trend.update((high + low) / 2.0)

        if len(self._closes) >= 3 and len(self._highs) >= int(self.config.reversal_length):
            length = int(self.config.reversal_length)
            raw = stochastic_value(
                close,
                tuple(list(self._highs)[-length:]),
                tuple(list(self._lows)[-length:]),
            )
            if raw is not None:
                self._raw_stoch.append(raw)
            if len(self._raw_stoch) >= int(self.config.k_smoothing):
                fast = sum(self._raw_stoch) / len(self._raw_stoch)
                self._fast_stoch.append(fast)
            if len(self._fast_stoch) >= int(self.config.d_length):
                slow = sum(self._fast_stoch) / len(self._fast_stoch)
                self._reversal_position = reversal123_state(
                    (self._closes[-3], self._closes[-2], self._closes[-1]),
                    fast=self._fast_stoch[-1],
                    slow=slow,
                    level=float(self.config.level),
                    previous=self._reversal_position,
                )

        signal = 0
        if self._reversal_position == 1 and trend_position == 1:
            signal = 1
        elif self._reversal_position == -1 and trend_position == -1:
            signal = -1
        if self.config.trade_reverse and signal != 0:
            signal = -signal

        if not trade or signal == self._executed_signal or self._has_pending():
            return signal
        self._rebalance(signal, close)
        self._executed_signal = signal
        return signal

    def _rebalance(self, desired: int, close: float) -> None:
        """Target stance: 0 flattens; an opposite side closes first and opens on close."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _risk_exit_active(self, bar: Bar) -> bool:
        """Apply the loss exit and the persistent exit latch; True while exiting."""
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if not self._exit_pending:
            return False
        return self._latch_exit(in_position)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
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
        """Completed-bar loss check against the actual average fill (scaled by 100)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it unprotected.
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

    def on_position_closed(self, event) -> None:
        """Open a deferred flip only once actually flat with no pending orders."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        """Size one opening order from the Runtime exposure snapshot; never assumes flat."""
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._reversal_position = 0
        self._trend.reset()
        self._executed_signal = 0
