from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "obv-pyramid"


class ObvSignal:
    """Compute the detrended cumulative OBV crossover used by the source."""

    def __init__(self, fast_length: int, slow_length: int, obv_length: int) -> None:
        self.fast = ExponentialMovingAverage(fast_length)
        self.slow = ExponentialMovingAverage(slow_length)
        self.obv_length = obv_length
        self._cumulative_obv = 0.0
        self._obv_values: deque[float] = deque(maxlen=obv_length)
        self._previous_close: float | None = None
        self._previous_detrended: float | None = None

    @property
    def initialized(self) -> bool:
        return (
            self.fast.initialized
            and self.slow.initialized
            and len(self._obv_values) == self.obv_length
        )

    def update(self, close: float, volume: float) -> bool:
        """Return true only when filtered detrended OBV crosses above zero."""
        if self._previous_close is not None:
            if close > self._previous_close:
                self._cumulative_obv += volume
            elif close < self._previous_close:
                self._cumulative_obv -= volume

        self._obv_values.append(self._cumulative_obv)
        self.fast.update_raw(close)
        self.slow.update_raw(close)

        signal = False
        if len(self._obv_values) == self.obv_length:
            average = sum(self._obv_values) / self.obv_length
            detrended = self._cumulative_obv - average
            signal = (
                self.initialized
                and self._previous_detrended is not None
                and self._previous_detrended <= 0.0
                and detrended > 0.0
                and float(self.fast.value) > float(self.slow.value)
            )
            self._previous_detrended = detrended

        self._previous_close = close
        return signal

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self._cumulative_obv = 0.0
        self._obv_values.clear()
        self._previous_close = None
        self._previous_detrended = None


class ObvPyramidConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 250
    slow_length: PositiveInt = 500
    obv_length: PositiveInt = 20
    take_profit_percent: PositiveFloat = 3.0
    stop_loss_percent: PositiveFloat = 10.0
    max_entries: PositiveInt = 5
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ObvPyramid(Strategy):
    """Long-only EMA-filtered OBV crossover strategy with pyramiding.

    FMZ index 2784, strategy 434709. The source runs on one-hour bars, sizes
    each entry at 20 percent of equity, and permits five simultaneous entries
    through ``pyramiding=5``. Entry statements six and seven are unreachable
    while that limit is active. Each open hedged position is evaluated against
    the source percent-based profit and loss distances on every completed bar.

    Changelog 2026-09-26: Strategy Refactor V3. Each entry (at most the source's
    ``max_entries`` simultaneous positions) is one ``order_fraction`` leg sized by
    the shared managed capital-fraction decision against the Runtime exposure
    snapshot, replacing the account-balance ``allocation_per_entry``; the static
    invariant ``order_fraction x max_entries <= max_total_exposure_fraction`` is
    validated. Per-entry levels are rebuilt from each position's actual
    ``avg_px_open`` every bar (so they survive a restart), and a triggered
    per-entry close is retried reduce-only until that position is flat.
    """

    def __init__(self, config: ObvPyramidConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = ObvSignal(
            int(config.fast_length),
            int(config.slow_length),
            int(config.obv_length),
        )
        self._exit_levels: dict[str, tuple[float, float]] = {}
        self._closing_positions: set[str] = set()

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

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        long_signal = self._signal.update(close, bar.volume.as_double())
        if not trade:
            return long_signal

        self._exit_triggered_positions(bar)
        if (
            long_signal
            and len(self._open_positions()) < int(self.config.max_entries)
            and not self._has_pending_orders()
        ):
            self._enter(close)
        return long_signal

    def _open_positions(self):
        """Return separate entry positions when the venue uses hedging OMS."""
        return self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )

    def _exit_triggered_positions(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        profit_distance = close * float(self.config.take_profit_percent) / 100.0
        loss_distance = close * float(self.config.stop_loss_percent) / 100.0
        positions = self._open_positions()
        open_ids = {str(position.id) for position in positions}
        self._exit_levels = {
            position_id: levels
            for position_id, levels in self._exit_levels.items()
            if position_id in open_ids
        }
        self._closing_positions.intersection_update(open_ids)
        pending = self._has_pending_orders()

        for position in positions:
            position_id = str(position.id)
            entry_price = float(position.avg_px_open)
            active_levels = self._exit_levels.get(position_id)
            if position_id in self._closing_positions:
                if not pending:
                    # Latched: the earlier close did not flatten it; retry reduce-only.
                    self.close_position(position, reduce_only=True)
            elif active_levels is not None and (
                low <= active_levels[0] or high >= active_levels[1]
            ):
                self.close_position(position, reduce_only=True)
                self._closing_positions.add(position_id)
            self._exit_levels[position_id] = (
                entry_price - loss_distance,
                entry_price + profit_distance,
            )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal.reset()
        self._exit_levels.clear()
        self._closing_positions.clear()
