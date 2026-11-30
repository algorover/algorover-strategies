from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class SignalDecision:
    """Orders requested after processing one completed source bar."""

    close_all: bool = False
    close_long: bool = False
    close_short: bool = False
    enter_long: bool = False
    enter_short: bool = False


class _Ema:
    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._signal = _Ema(signal)

    def update(self, close: float) -> float:
        line = self._fast.update(close) - self._slow.update(close)
        return line - self._signal.update(line)


class _Supertrend:
    """Streaming equivalent of Pine ``ta.supertrend`` using Wilder ATR."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self._true_ranges: list[float] = []
        self._atr: float | None = None
        self._prev_close: float | None = None
        self._upper: float | None = None
        self._lower: float | None = None
        self._supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> tuple[int | None, int | None]:
        previous_direction = self.direction
        if self._prev_close is None:
            true_range = high - low
        else:
            true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))

        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.atr_period:
                self._atr = sum(self._true_ranges) / self.atr_period
        else:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        if self._atr is not None:
            midpoint = (high + low) / 2.0
            basic_upper = midpoint + self.factor * self._atr
            basic_lower = midpoint - self.factor * self._atr
            prior_upper = self._upper
            prior_lower = self._lower
            prior_close = self._prev_close

            if prior_upper is None or prior_close is None:
                upper = basic_upper
                lower = basic_lower
            else:
                upper = (
                    basic_upper
                    if basic_upper < prior_upper or prior_close > prior_upper
                    else prior_upper
                )
                lower = (
                    basic_lower
                    if basic_lower > prior_lower or prior_close < prior_lower
                    else prior_lower
                )

            if self._supertrend is None or prior_upper is None:
                direction = 1
            elif self._supertrend == prior_upper:
                direction = -1 if close > upper else 1
            else:
                direction = 1 if close < lower else -1

            self._upper = upper
            self._lower = lower
            self.direction = direction
            self._supertrend = lower if direction == -1 else upper

        self._prev_close = close
        return previous_direction, self.direction


class _SignalEngine:
    """Combine 3-minute Supertrend flips with the prior 30-minute MACD histogram."""

    def __init__(
        self,
        atr_period: int,
        factor: float,
        macd_fast: int,
        macd_slow: int,
        macd_signal: int,
    ) -> None:
        self._supertrend = _Supertrend(atr_period, factor)
        self._macd = _Macd(macd_fast, macd_slow, macd_signal)
        self._current_histogram: float | None = None
        self._previous_returned_histogram: float | None = None
        self._aggregate_close: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        close_time: datetime,
    ) -> SignalDecision:
        previous_direction, direction = self._supertrend.update(high, low, close)
        prior_histogram = self._previous_returned_histogram

        self._aggregate_close = close
        if close_time.minute % 30 == 0:
            self._current_histogram = self._macd.update(self._aggregate_close)
        self._previous_returned_histogram = self._current_histogram

        if previous_direction is None or direction is None or prior_histogram is None:
            return SignalDecision()

        long_flip = previous_direction > direction
        short_flip = previous_direction < direction
        bar_open = close_time - timedelta(minutes=3)

        if bar_open.hour == 15 and bar_open.minute == 15:
            return SignalDecision(close_all=True)
        if bar_open.hour == 9 and bar_open.minute == 30:
            if long_flip or prior_histogram > 0.0:
                return SignalDecision(enter_long=True)
            if short_flip or prior_histogram < 0.0:
                return SignalDecision(enter_short=True)
            return SignalDecision()
        if long_flip:
            return SignalDecision(
                close_short=True,
                enter_long=prior_histogram > 0.0,
            )
        if short_flip:
            return SignalDecision(
                close_long=True,
                enter_short=prior_histogram < 0.0,
            )
        return SignalDecision()


STRATEGY_SLUG = "dynamic-intraday-supertrend-macd"


def _stop_hit(side: int, avg_entry_price: float | None, high: float, low: float,
              stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed."""
    if side == 0:
        return False
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicIntradaySupertrendMacdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 7
    factor: PositiveFloat = 1.0
    macd_fast: PositiveInt = 2
    macd_slow: PositiveInt = 8
    macd_signal: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicIntradaySupertrendMacd(Strategy):
    """Intraday Supertrend reversal strategy confirmed by a 30-minute MACD histogram.

    The source evaluates on 3-minute bars, closes at 15:15 UTC, and opens a daily
    position at 09:30 UTC. Outside those times, a Supertrend reversal closes the
    opposite position and enters only when the prior MACD histogram agrees.

    Managed runtime: one position sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot. Reversals close reduce-only first
    and open the new side only once flat with no pending orders. A
    ``stop_loss_pct`` stop from the actual average fill latches a reduce-only
    exit until flat with no orders.
    """

    def __init__(self, config: DynamicIntradaySupertrendMacdConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        self.instrument: Instrument | None = None
        self._signals = _SignalEngine(
            atr_period=int(config.atr_period),
            factor=float(config.factor),
            macd_fast=int(config.macd_fast),
            macd_slow=int(config.macd_slow),
            macd_signal=int(config.macd_signal),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, execute=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._advance(bar, execute=True)

    def _advance(self, bar: Bar, *, execute: bool) -> SignalDecision:
        close_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        decision = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            close_time=close_time,
        )
        if execute:
            self._execute(decision, bar)
        return decision

    def _execute(self, decision: SignalDecision, bar: Bar) -> None:
        instrument_id = self.config.instrument_id
        price = bar.close.as_double()
        self._last_close = price
        current_side = self._current_side()
        if self._exit_pending or self._stop_required(bar, current_side):
            self._latch_risk_exit(current_side)
            return
        if self._has_pending():
            return
        target = 1 if decision.enter_long else (-1 if decision.enter_short else 0)
        if decision.close_all:
            self._pending_reversal = 0
            if current_side != 0:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if target != 0 and target != current_side:
            # Opposite side is closed reduce-only first; the entry opens only when flat.
            self._reverse_or_enter(target, current_side, price)
            return
        if (decision.close_long and current_side > 0) or (decision.close_short and current_side < 0):
            self._pending_reversal = 0
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if current_side == 0 and self._pending_reversal != 0:
            # The reversal close filled while another order was still pending.
            pending = self._pending_reversal
            self._pending_reversal = 0
            self._open(pending, price)

    def _open(self, target: int, price: float) -> None:
        self._enter(OrderSide.BUY if target > 0 else OrderSide.SELL, price)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _latch_risk_exit(self, current_side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if current_side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_required(self, bar: Bar, current_side: int) -> bool:
        if current_side == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(current_side, avg, bar.high.as_double(), bar.low.as_double(),
                         float(self.config.stop_loss_pct))

    def _reverse_or_enter(self, target: int, current_side: int, price: float) -> None:
        """Close the opposite side reduce-only first; open only once actually flat."""
        if current_side == target:
            return
        if current_side != 0:
            self.cancel_all_orders(self.config.instrument_id)
            self._pending_reversal = target
            self._last_close = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._open(target, self._last_close)

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
        self._signals = _SignalEngine(
            atr_period=int(self.config.atr_period),
            factor=float(self.config.factor),
            macd_fast=int(self.config.macd_fast),
            macd_slow=int(self.config.macd_slow),
            macd_signal=int(self.config.macd_signal),
        )
