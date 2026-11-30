from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Deque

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

STRATEGY_SLUG = "dual-golden-cross-reversal"


def reversal_123_signal(
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
    previous_signal: int,
) -> int:
    """Return the sticky Pine 123-reversal stance for one completed bar."""
    if (
        close_two_bars_ago < previous_close
        and close > previous_close
        and fast < slow
        and fast > level
    ):
        return 1
    if (
        close_two_bars_ago > previous_close
        and close < previous_close
        and fast > slow
        and fast < level
    ):
        return -1
    return previous_signal


def prime_number_bands(
    price: float,
    tolerance_pct: float,
    previous_upper: float,
    previous_lower: float,
) -> tuple[float, float]:
    """Return the Pine prime bands using its integer loop and fixed divisor bound."""
    base = int(round(price))
    if base <= 0:
        return previous_upper, previous_lower
    distance = int(base * tolerance_pct / 100.0)
    root = int(base**0.5)

    upper = 0
    for candidate in range(base, base + distance + 1):
        upper = candidate
        for divisor in range(2, root + 1):
            if candidate % divisor == 0:
                upper = 0
                break
        if upper > 0:
            break

    lower = 0
    for candidate in range(base, base - distance - 1, -1):
        lower = candidate
        for divisor in range(2, root + 1):
            if candidate % divisor == 0:
                lower = 0
                break
        if lower > 0:
            break

    return (
        previous_upper if upper == 0 else float(upper),
        previous_lower if lower == 0 else float(lower),
    )


def combined_signal(reversal_signal: int, band_signal: int, reverse: bool) -> int:
    """Combine matching stances and flatten when the two components disagree."""
    signal = reversal_signal if reversal_signal == band_signal else 0
    return -signal if reverse else signal


class DualGoldenCrossReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    tolerance_pct: PositiveFloat = 5.0
    pnb_length: PositiveInt = 5
    reverse: bool = False
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualGoldenCrossReversal(Strategy):
    """FMZ 430985 123 reversal and Prime Number Bands consensus strategy.

    The source evaluates completed 4-hour bars. Each component keeps its last stance,
    while the combined strategy holds a position only when both stances agree. A zero
    combined signal closes the current position. Pine's default order size is replaced
    by managed ``order_fraction`` sizing because it has no portable account-independent quantity.

    Strategy Refactor V3 (2026-09-25): every opening order is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current equity, gross
    position and reserved opening orders). An opposite stance closes the open position reduce-only first; the new side opens only in
    ``on_position_closed`` once the account is flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. After a loss exit, re-entry in the stopped direction waits until the stance changes.
    """

    def __init__(self, config: DualGoldenCrossReversalConfig) -> None:
        super().__init__(config)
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
        self._stopped_side = 0
        self._closes: Deque[float] = deque(maxlen=max(3, config.reversal_length))
        self._highs: Deque[float] = deque(maxlen=config.reversal_length)
        self._lows: Deque[float] = deque(maxlen=config.reversal_length)
        self._raw_k: Deque[float | None] = deque(maxlen=config.k_smoothing)
        self._fast_k: Deque[float | None] = deque(maxlen=config.d_length)
        self._upper_bands: Deque[float] = deque(maxlen=config.pnb_length)
        self._lower_bands: Deque[float] = deque(maxlen=config.pnb_length)
        self._previous_upper = 0.0
        self._previous_lower = 0.0
        self._reversal_stance = 0
        self._band_stance = 0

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
        target = self._advance(bar, trade=True)
        if self._risk_exit_active(bar) or target is None or self._has_pending():
            return
        self._rebalance(target, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_closes = tuple(self._closes)

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        raw_k: float | None = None
        if len(self._highs) == self.config.reversal_length:
            lowest = min(self._lows)
            span = max(self._highs) - lowest
            if span > 0.0:
                raw_k = 100.0 * (close - lowest) / span
        self._raw_k.append(raw_k)

        fast: float | None = None
        if len(self._raw_k) == self.config.k_smoothing and all(
            value is not None for value in self._raw_k
        ):
            fast = sum(value for value in self._raw_k if value is not None) / len(self._raw_k)
        self._fast_k.append(fast)

        slow: float | None = None
        if len(self._fast_k) == self.config.d_length and all(
            value is not None for value in self._fast_k
        ):
            slow = sum(value for value in self._fast_k if value is not None) / len(self._fast_k)
        if len(prior_closes) >= 2 and fast is not None and slow is not None:
            self._reversal_stance = reversal_123_signal(
                prior_closes[-2],
                prior_closes[-1],
                close,
                fast,
                slow,
                float(self.config.level),
                self._reversal_stance,
            )

        previous_channel_ready = len(self._upper_bands) == self.config.pnb_length
        previous_highest = max(self._upper_bands) if previous_channel_ready else None
        previous_lowest = min(self._lower_bands) if previous_channel_ready else None
        upper, lower = prime_number_bands(
            high,
            float(self.config.tolerance_pct),
            self._previous_upper,
            self._previous_lower,
        )
        self._previous_upper = upper
        self._previous_lower = lower
        self._upper_bands.append(upper)
        self._lower_bands.append(lower)
        if previous_highest is not None and close > previous_highest:
            self._band_stance = 1
        elif previous_lowest is not None and close < previous_lowest:
            self._band_stance = -1

        signal = combined_signal(
            self._reversal_stance,
            self._band_stance,
            self.config.reverse,
        )
        return signal if trade else None

    def _rebalance(self, desired: int, close: float) -> None:
        """Target stance: 0 flattens; an opposite side closes first and opens on close."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired != self._stopped_side:
            self._stopped_side = 0
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        if desired == self._stopped_side:
            # No re-entry into the stopped direction until the stance changes.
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
            self._stopped_side = 1 if is_long else -1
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
        self._stopped_side = 0
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_k.clear()
        self._fast_k.clear()
        self._upper_bands.clear()
        self._lower_bands.clear()
        self._previous_upper = 0.0
        self._previous_lower = 0.0
        self._reversal_stance = 0
        self._band_stance = 0
