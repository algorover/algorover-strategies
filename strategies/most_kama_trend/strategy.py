from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import fsum

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "most-kama-trend"


SOURCE_TYPES = frozenset({"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"})


def select_source(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    source_type: str,
) -> float:
    """Return the configured Pine price source for one completed bar."""
    if source_type == "close":
        return close
    if source_type == "high":
        return high
    if source_type == "low":
        return low
    if source_type == "open":
        return open_price
    if source_type == "hl2":
        return (high + low) / 2.0
    if source_type == "hlc3":
        return (high + low + close) / 3.0
    if source_type == "hlcc4":
        return (high + low + close + close) / 4.0
    if source_type == "ohlc4":
        return (open_price + high + low + close) / 4.0
    raise ValueError(f"Unsupported source_type: {source_type}")


class PineKamaState:
    """Reproduce the supplied Pine KAMA recurrence and zero-value seed."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("KAMA length must be positive")
        self.length = length
        self._sources: deque[float] = deque(maxlen=length + 1)
        self.value: float | None = None

    def update(self, source: float) -> float | None:
        """Update KAMA and return None until src[length] is available."""
        self._sources.append(source)
        if len(self._sources) < self.length + 1:
            return None

        values = tuple(self._sources)
        noise = fsum(
            abs(values[index] - values[index - 1])
            for index in range(1, len(values))
        )
        signal = abs(values[-1] - values[0])
        efficiency_ratio = signal / noise if noise != 0.0 else 0.0
        smoothing = (efficiency_ratio * (0.666 - 0.0645) + 0.0645) ** 2
        prior = self.value if self.value is not None else 0.0
        self.value = prior + smoothing * (source - prior)
        return self.value

    def reset(self) -> None:
        """Clear the source window and recurrence value."""
        self._sources.clear()
        self.value = None


class MostState:
    """Track Pine MOST bands, direction, and crossover events."""

    def __init__(self, stop_loss_percent: float) -> None:
        if stop_loss_percent < 0.0:
            raise ValueError("stop_loss_percent must be non-negative")
        self.stop_loss_percent = stop_loss_percent
        self.long_stop: float | None = None
        self.short_stop: float | None = None
        self.direction = 1
        self.previous_average: float | None = None
        self.previous_most: float | None = None

    def update(self, average: float) -> str | None:
        """Return buy or sell when the average crosses the current MOST line."""
        offset = average * self.stop_loss_percent * 0.01
        raw_long_stop = average - offset
        raw_short_stop = average + offset
        previous_long = self.long_stop if self.long_stop is not None else raw_long_stop
        previous_short = self.short_stop if self.short_stop is not None else raw_short_stop

        self.long_stop = (
            max(raw_long_stop, previous_long)
            if average > previous_long
            else raw_long_stop
        )
        self.short_stop = (
            min(raw_short_stop, previous_short)
            if average < previous_short
            else raw_short_stop
        )

        if self.direction == -1 and average > previous_short:
            self.direction = 1
        elif self.direction == 1 and average < previous_long:
            self.direction = -1

        most = self.long_stop if self.direction == 1 else self.short_stop
        signal = None
        if self.previous_average is not None and self.previous_most is not None:
            if average > most and self.previous_average <= self.previous_most:
                signal = "buy"
            elif average < most and self.previous_average >= self.previous_most:
                signal = "sell"

        self.previous_average = average
        self.previous_most = most
        return signal

    def reset(self) -> None:
        """Restore Pine's initial direction and empty trailing state."""
        self.long_stop = None
        self.short_stop = None
        self.direction = 1
        self.previous_average = None
        self.previous_most = None


def position_action(*, signal: str | None, is_long: bool) -> str | None:
    """Map Pine's long-only entry and close calls to a portfolio action."""
    if signal == "buy" and not is_long:
        return "enter_long"
    if signal == "sell" and is_long:
        return "close_long"
    return None


class MostKamaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MOST and KAMA trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 3
    stop_loss_percent: float = 3.3
    source_type: str = "close"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MostKamaTrend(Strategy):
    """Open long on a KAMA/MOST crossover and close it on a crossunder.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing 100% of the
    free account balance). The MOST line trails the KAMA average rather than the entry,
    so ``stop_loss_pct`` adds a loss exit from the actual average entry on every completed
    bar (also after a restart); a net position without a strategy position record is
    closed. Risk exits latch (cancel orders, reduce-only close) until flat.
    """

    def __init__(self, config: MostKamaTrendConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.kama = PineKamaState(config.ma_length)
        self.most = MostState(config.stop_loss_percent)
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.source_type not in SOURCE_TYPES:
            raise ValueError(f"Unsupported source_type: {self.config.source_type}")
        if not 0.1 <= self.config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required = self.config.bar_type.spec.timedelta * (self.config.ma_length + 2)
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signal is None or self._has_pending():
            return
        action = position_action(signal=signal, is_long=is_long)
        if action == "enter_long":
            self._enter_long(bar.close.as_double())
        elif action == "close_long":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_signal(self, bar: Bar) -> str | None:
        source = select_source(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            source_type=self.config.source_type,
        )
        average = self.kama.update(source)
        return self.most.update(average) if average is not None else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self.kama.reset()
        self.most.reset()
        self._exit_pending = False
