from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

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


NEW_YORK = ZoneInfo("America/New_York")
STRATEGY_SLUG = "tsi-crossover-strategy"


class TsiCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tsi_long_length: PositiveInt = 8
    tsi_short_length: PositiveInt = 8
    signal_length: PositiveInt = 3
    lower_line: float = -50.0
    upper_line: float = 50.0
    required_bars_between_entries: PositiveInt = 12
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00073


class _PineEma:
    """EMA seeded with an SMA after the requested number of valid values."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.alpha = 2.0 / (length + 1.0)
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return None
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _DoubleEma:
    def __init__(self, first_length: int, second_length: int) -> None:
        self.first = _PineEma(first_length)
        self.second = _PineEma(second_length)

    def update(self, value: float | None) -> float | None:
        return self.second.update(self.first.update(value))


class _TsiState:
    """Incremental TSI state returning value, signal, crossover, and crossunder."""

    def __init__(self, long_length: int, short_length: int, signal_length: int) -> None:
        self.pc = _DoubleEma(long_length, short_length)
        self.abs_pc = _DoubleEma(long_length, short_length)
        self.signal = _PineEma(signal_length)
        self.previous_close: float | None = None
        self.previous_tsi: float | None = None
        self.previous_signal: float | None = None

    def update(self, close: float) -> tuple[float | None, float | None, bool, bool]:
        change = None if self.previous_close is None else close - self.previous_close
        self.previous_close = close
        smoothed_pc = self.pc.update(change)
        smoothed_abs_pc = self.abs_pc.update(None if change is None else abs(change))
        tsi = None
        if smoothed_pc is not None and smoothed_abs_pc not in (None, 0.0):
            tsi = 100.0 * smoothed_pc / smoothed_abs_pc
        signal = self.signal.update(tsi)
        crossover = (
            tsi is not None
            and signal is not None
            and self.previous_tsi is not None
            and self.previous_signal is not None
            and tsi > signal
            and self.previous_tsi <= self.previous_signal
        )
        crossunder = (
            tsi is not None
            and signal is not None
            and self.previous_tsi is not None
            and self.previous_signal is not None
            and tsi < signal
            and self.previous_tsi >= self.previous_signal
        )
        if tsi is not None and signal is not None:
            self.previous_tsi = tsi
            self.previous_signal = signal
        return tsi, signal, crossover, crossunder


def _entry_intent(
    signal_value: float | None,
    crossover: bool,
    crossunder: bool,
    lower_line: float,
    upper_line: float,
) -> OrderSide | None:
    """Return the source entry direction, or None when no entry qualifies."""
    if signal_value is None:
        return None
    if signal_value < lower_line and crossover:
        return OrderSide.BUY
    if signal_value > upper_line and crossunder:
        return OrderSide.SELL
    return None


def _session_allows(bar_open_ns: int) -> bool:
    """Match Pine session 1000-1530:23456 in the America/New_York zone."""
    local = datetime.fromtimestamp(bar_open_ns / 1_000_000_000, tz=timezone.utc).astimezone(
        NEW_YORK,
    )
    minute = local.hour * 60 + local.minute
    return local.weekday() < 5 and 10 * 60 <= minute < 15 * 60 + 30


class TsiCrossoverStrategy(Strategy):
    """Bar-based port of FMZ strategy 453665 using its executable Pine logic.

    Managed runtime (Strategy Refactor V3): every opening is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy fixed 1 HYPE) against the
    Runtime exposure snapshot. When an opposite crossover closes the position and the same
    bar also qualifies an entry, the new side opens only from ``on_position_closed`` once
    flat with no pending orders. The source has no stop, so a ``stop_loss_pct`` loss exit
    from the actual average fill is checked on completed bars; it closes through a
    persistent exit latch (cancel orders, reduce-only close until flat with nothing
    pending). A position without an average price is latch-closed.
    """

    def __init__(self, config: TsiCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.lower_line >= config.upper_line:
            raise ValueError("lower_line must be less than upper_line")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tsi = _TsiState(
            int(config.tsi_long_length),
            int(config.tsi_short_length),
            int(config.signal_length),
        )
        self._bar_index = -1
        self._last_entry_bar: int | None = None
        self._exit_pending = False
        self._deferred_entry: OrderSide | None = None
        self._last_close = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        _, signal, crossover, crossunder = self._update(bar)
        self._deferred_entry = None
        self._last_close = bar.close.as_double()
        if self._exit_pending and self._latch_exit():
            return
        if self._stop_hit(bar):
            self._latch_exit()
            return
        if signal is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        closing = (is_long and crossunder) or (is_short and crossover)

        # Pine evaluates the session on the five-minute bar opening timestamp.
        bar_open_ns = bar.ts_event - 5 * 60 * 1_000_000_000
        spacing_ok = (
            self._last_entry_bar is None
            or self._bar_index - self._last_entry_bar
            > int(self.config.required_bars_between_entries)
        )
        side = None
        if _session_allows(bar_open_ns) and spacing_ok:
            side = _entry_intent(
                signal,
                crossover,
                crossunder,
                float(self.config.lower_line),
                float(self.config.upper_line),
            )
        if side is not None:
            # Pine updates lastEntryBar even when pyramiding suppresses a same-side entry.
            self._last_entry_bar = self._bar_index
        same_side = (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        if closing:
            if side is not None and not same_side:
                # Close the old side first; the new side opens only once actually flat.
                self._deferred_entry = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is not None and not same_side and not (is_long or is_short):
            self._enter(side)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._deferred_entry
        if side is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending():
            return
        self._deferred_entry = None
        self._enter(side)

    def _stop_hit(self, bar: Bar) -> bool:
        """Return True when the completed bar breached the stop from the actual average."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        average = float(positions[0].avg_px_open) if positions else 0.0
        if average <= 0.0:
            return True  # untracked position: fail closed
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if not self._is_flat():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )

    def _update(self, bar: Bar) -> tuple[float | None, float | None, bool, bool]:
        self._bar_index += 1
        return self._tsi.update(bar.close.as_double())

    def _enter(self, side: OrderSide) -> None:
        quantity = self._qty(self._last_close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self._last_close = 0.0
