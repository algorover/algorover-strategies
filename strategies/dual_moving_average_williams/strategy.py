from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-williams"


class PineEmaState:
    """Calculate a Pine-style EMA seeded by a simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, price: float) -> float | None:
        if self.value is None:
            self._seed.append(price)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * price + (1.0 - alpha) * self.value
        return self.value


class EmaStanceState:
    """Preserve the source EMA stance across bars without a new transition."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._ema = PineEmaState(period)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.value = 0

    def update(self, high: float, low: float, close: float) -> int:
        ema = self._ema.update(close)
        if (
            ema is not None
            and self._previous_high is not None
            and self._previous_low is not None
            and self._previous_close is not None
        ):
            highest = max(high, self._previous_high)
            lowest = min(low, self._previous_low)
            selected = lowest if lowest > ema or highest < ema else highest
            if selected > self._previous_close:
                self.value = -1
            elif selected < self._previous_close:
                self.value = 1
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        return self.value


class DisplacedSmaState:
    """Calculate an SMA and return its value from the configured bar offset."""

    def __init__(self, period: int, offset: int) -> None:
        self.period = period
        self.offset = offset
        self._prices: deque[float] = deque(maxlen=period)
        self._values: deque[float | None] = deque(maxlen=offset + 1)

    def update(self, price: float) -> float | None:
        self._prices.append(price)
        current = None
        if len(self._prices) == self.period:
            current = sum(self._prices) / self.period
        self._values.append(current)
        if len(self._values) <= self.offset:
            return None
        return self._values[0]


class WilliamsStanceState:
    """Track the persistent stance of the three displaced Williams averages."""

    def __init__(
        self,
        long_period: int,
        medium_period: int,
        short_period: int,
        long_offset: int,
        medium_offset: int,
        short_offset: int,
    ) -> None:
        self._long = DisplacedSmaState(long_period, long_offset)
        self._medium = DisplacedSmaState(medium_period, medium_offset)
        self._short = DisplacedSmaState(short_period, short_offset)
        self.value = 0

    def update(self, high: float, low: float, close: float) -> int:
        median = (high + low) / 2.0
        long_value = self._long.update(median)
        medium_value = self._medium.update(median)
        short_value = self._short.update(median)
        if long_value is None or medium_value is None or short_value is None:
            return self.value
        if close < short_value < medium_value < long_value:
            self.value = -1
        elif close > short_value > medium_value > long_value:
            self.value = 1
        return self.value


def combined_signal(
    ema_stance: int,
    williams_stance: int,
    reverse: bool = False,
    after_start: bool = True,
) -> int:
    """Return the source position signal: long, short, or flat."""
    signal = 0
    if after_start and ema_stance == williams_stance and ema_stance in (-1, 1):
        signal = ema_stance
    return -signal if reverse else signal


class DualMovingAverageWilliamsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 14
    long_length: PositiveInt = 13
    medium_length: PositiveInt = 8
    short_length: PositiveInt = 5
    long_offset: PositiveInt = 8
    medium_offset: PositiveInt = 5
    short_offset: PositiveInt = 3
    reverse: bool = False
    start_day: PositiveInt = 1
    start_month: PositiveInt = 1
    start_year: PositiveInt = 2005
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0015


class DualMovingAverageWilliams(Strategy):
    """Combine the source EMA and displaced Williams average stances.

    A position is held only while both persistent sub-strategy stances agree.
    Disagreement closes the current position, and an opposite agreement first
    flattens the position before opening the other side on a later bar.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the legacy fixed 1-unit quantity maps to ``order_fraction``.
    Entries are only taken when flat with no pending orders. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualMovingAverageWilliamsConfig) -> None:
        super().__init__(config)
        if int(config.start_month) > 12:
            raise ValueError("start_month must be <= 12")
        if int(config.start_day) > 31:
            raise ValueError("start_day must be <= 31")
        try:
            start = datetime(
                int(config.start_year),
                int(config.start_month),
                int(config.start_day),
                tzinfo=timezone.utc,
            )
        except ValueError as exc:
            raise ValueError("start date must be a valid UTC calendar date") from exc
        self._start_ns = int(start.timestamp() * 1_000_000_000)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_stance = EmaStanceState(int(config.ema_length))
        self._williams_stance = self._new_williams_state()

    def _new_williams_state(self) -> WilliamsStanceState:
        return WilliamsStanceState(
            int(self.config.long_length),
            int(self.config.medium_length),
            int(self.config.short_length),
            int(self.config.long_offset),
            int(self.config.medium_offset),
            int(self.config.short_offset),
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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        if self._risk_exit(bar.high.as_double(), bar.low.as_double()):
            return
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal == 0:
            if is_long or is_short:
                self._close_position()
            return
        if signal == 1:
            if is_short:
                self._close_position()
            elif not is_long:
                self._enter(OrderSide.BUY, bar.close.as_double())
            return
        if is_long:
            self._close_position()
        elif not is_short:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> int:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ema_stance = self._ema_stance.update(high, low, close)
        williams_stance = self._williams_stance.update(high, low, close)
        return combined_signal(
            ema_stance,
            williams_stance,
            reverse=bool(self.config.reverse),
            after_start=bar.ts_event > self._start_ns,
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

    def _risk_exit(self, high: float, low: float) -> bool:
        """Return True while the loss exit latch owns this bar."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if not (self._exit_pending or stop_hit):
            return False
        return self._latch_exit(in_position)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ema_stance = EmaStanceState(int(self.config.ema_length))
        self._williams_stance = self._new_williams_state()
