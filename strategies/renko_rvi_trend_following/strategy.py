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


STRATEGY_SLUG = "renko-rvi-trend-following"

@dataclass(frozen=True)
class RenkoState:
    upper: float
    lower: float


def advance_renko(
    state: RenkoState | None,
    high: float,
    low: float,
    close: float,
    atr: float | None,
) -> tuple[RenkoState | None, bool]:
    """Advance the source Renko state and report an upward brick event."""
    if atr is None:
        return state, False
    if state is None:
        midpoint = (high + low) / 2.0
        return RenkoState(midpoint + atr / 2.0, midpoint - atr / 2.0), False

    height = state.upper - state.lower
    for brick_count in (3, 2, 1):
        if close >= state.upper + height * brick_count:
            return RenkoState(
                state.upper + atr * brick_count,
                state.upper + atr * (brick_count - 1),
            ), True
    for brick_count in (3, 2, 1):
        if close <= state.lower - height * brick_count:
            return RenkoState(
                state.lower - atr * (brick_count - 1),
                state.lower - atr * brick_count,
            ), False
    return state, False


def relative_vigor_value(
    weighted_changes: deque[float],
    weighted_ranges: deque[float],
) -> float:
    """Return the source RVI ratio, including its zero-denominator fallback."""
    denominator = sum(weighted_ranges)
    return sum(weighted_changes) / denominator if denominator != 0.0 else 0.0


def crossed_under(
    previous_value: float,
    previous_signal: float,
    value: float,
    signal: float,
) -> bool:
    """Match Pine crossunder semantics for two fully formed observations."""
    return value < signal and previous_value >= previous_signal


class RenkoRviTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 9
    rvi_length: PositiveInt = 9
    sma_length: PositiveInt = 5
    current_sma_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RenkoRviTrendFollowing(Strategy):
    """Enter long on source Renko up events and exit on an RVI crossunder.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage below the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: RenkoRviTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.atr_length < 2:
            raise ValueError("atr_length must be at least 2")
        if config.rvi_length < 1:
            raise ValueError("rvi_length must be positive")
        if config.sma_length < 2:
            raise ValueError("sma_length must be at least 2")
        if config.current_sma_length < 2:
            raise ValueError("current_sma_length must be at least 2")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ohlc: deque[tuple[float, float, float, float]] = deque(maxlen=4)
        self._weighted_changes: deque[float] = deque(maxlen=config.rvi_length)
        self._weighted_ranges: deque[float] = deque(maxlen=config.rvi_length)
        self._rvi_values: deque[float] = deque(maxlen=4)
        self._rvi_signals: deque[float] = deque(maxlen=2)
        self._true_ranges: deque[float] = deque(maxlen=config.atr_length)
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._renko: RenkoState | None = None
        self._exit_pending = False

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        upward_event, rvi_crossunder = self._update_state(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if rvi_crossunder:
            # The source submits its close after its entry, so a same-bar pair ends flat.
            self.cancel_all_orders(self.config.instrument_id)
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if upward_event and not self.portfolio.is_net_long(self.config.instrument_id):
            self._enter_long(bar.close.as_double())

    def _update_state(self, bar: Bar) -> tuple[bool, bool]:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.config.atr_length:
                self._atr = sum(self._true_ranges) / self.config.atr_length
        else:
            self._atr = (
                self._atr * (self.config.atr_length - 1) + true_range
            ) / self.config.atr_length

        self._renko, upward_event = advance_renko(
            self._renko,
            high,
            low,
            close,
            self._atr,
        )
        rvi_crossunder = self._update_rvi(open_price, high, low, close)
        return upward_event, rvi_crossunder

    def _update_rvi(self, open_price: float, high: float, low: float, close: float) -> bool:
        self._ohlc.append((open_price, high, low, close))
        if len(self._ohlc) < 4:
            return False

        changes = [item[3] - item[0] for item in self._ohlc]
        ranges = [item[1] - item[2] for item in self._ohlc]
        self._weighted_changes.append(
            (changes[3] + 2.0 * changes[2] + 2.0 * changes[1] + changes[0]) / 6.0
        )
        self._weighted_ranges.append(
            (ranges[3] + 2.0 * ranges[2] + 2.0 * ranges[1] + ranges[0]) / 6.0
        )
        if len(self._weighted_changes) < self.config.rvi_length:
            return False

        rvi = relative_vigor_value(self._weighted_changes, self._weighted_ranges)
        self._rvi_values.append(rvi)
        if len(self._rvi_values) < 4:
            return False
        signal = (
            self._rvi_values[3]
            + 2.0 * self._rvi_values[2]
            + 2.0 * self._rvi_values[1]
            + self._rvi_values[0]
        ) / 6.0
        self._rvi_signals.append(signal)
        if len(self._rvi_signals) < 2:
            return False
        return crossed_under(
            self._rvi_values[-2],
            self._rvi_signals[-2],
            self._rvi_values[-1],
            self._rvi_signals[-1],
        )

    def _enter_long(self, reference_price: float) -> None:
        quantity = self._quantity(reference_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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
        if not positions or not is_long:
            # Unrecorded (e.g. restart) or unexpected short net position: exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ohlc.clear()
        self._weighted_changes.clear()
        self._weighted_ranges.clear()
        self._rvi_values.clear()
        self._rvi_signals.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._atr = None
        self._renko = None
        self._exit_pending = False
