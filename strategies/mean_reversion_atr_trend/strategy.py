from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log, sqrt
from typing import Sequence

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mean-reversion-atr-trend"


def _population_std(values: Sequence[float]) -> float:
    """Return the population standard deviation used by Pine v4 ``stdev``."""
    mean = sum(values) / len(values)
    return sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _signal_state(
    atr_values: Sequence[float],
    log_returns: Sequence[float],
    prior_drifts: Sequence[float],
) -> tuple[bool, float]:
    """Return the current entry signal and drift value.

    ``atr_values`` and ``log_returns`` are complete rolling windows ending at
    the current bar. ``prior_drifts`` contains the two preceding drift values,
    ordered from older to newer.
    """
    atr_mean = sum(atr_values) / len(atr_values)
    atr_std = _population_std(atr_values)
    current_atr = atr_values[-1]
    diverted_atr = current_atr > atr_mean + atr_std or current_atr < atr_mean - atr_std

    return_mean = sum(log_returns) / len(log_returns)
    return_variance = _population_std(log_returns) ** 2
    drift = return_mean - 0.5 * return_variance
    rising = len(prior_drifts) >= 2 and drift > prior_drifts[-1] and drift > prior_drifts[-2]
    return diverted_atr and (rising or drift > 0.0), drift


class MeanReversionAtrTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_stop_length: PositiveInt = 14
    atr_stop_multiplier: PositiveFloat = 2.0
    volatility_length: PositiveInt = 20
    drift_length: PositiveInt = 20
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.027


class MeanReversionAtrTrend(Strategy):
    """Long-only ATR-divergence and log-drift strategy with a ratcheting stop.

    This is a bar-based port of FMZ strategy 427455. It enters when current ATR
    is outside its one-standard-deviation band and log-return drift is rising or
    positive. While long, the stop can only rise and is based on the current low
    minus a configurable ATR multiple. The source uses daily bars and allows one
    position entry at a time.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy fixed 1 ETH mapped to an
    order fraction at the benchmark-window median price). The ratcheting ATR stop is
    kept; its exit latches (cancel open orders, keep closing reduce-only) until
    actually flat with nothing pending. After a restart without a recorded stop, the
    stop is seeded from the actual average entry minus ATR x multiplier (or the long is
    closed when that is not possible).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart-safe stop and
    exit latch.
    """

    def __init__(self, config: MeanReversionAtrTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if float(config.atr_stop_multiplier) < 0.1:
            raise ValueError("atr_stop_multiplier must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stop_atr = AverageTrueRange(
            int(config.atr_stop_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._volatility_atr = AverageTrueRange(
            int(config.volatility_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._atr_values: deque[float] = deque(maxlen=int(config.volatility_length))
        self._log_returns: deque[float] = deque(maxlen=int(config.drift_length))
        self._drifts: deque[float] = deque(maxlen=2)
        self._previous_close: float | None = None
        self._stop_price = 0.0
        self._entry_submitted = False
        self._exit_pending = False
        self._deferred_entry = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        entry_signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long:
            if self._stop_price <= 0.0 and not self._entry_submitted:
                # Restart without a recorded stop: seed it from the actual average entry.
                self._stop_price = self._rebuild_stop()
                if self._stop_price <= 0.0:
                    self._stop_price = 0.0
                    self._latch_exit(True)
                    return
            if self._stop_atr.initialized:
                candidate = bar.low.as_double() - (
                    float(self._stop_atr.value) * float(self.config.atr_stop_multiplier)
                )
                self._stop_price = max(self._stop_price, candidate)
            if self._stop_price > 0.0 and bar.low.as_double() <= self._stop_price:
                self._stop_price = 0.0
                self._latch_exit(True)
            return

        self._stop_price = 0.0
        self._entry_submitted = False
        if not entry_signal or self._has_pending() or not self._stop_atr.initialized:
            return
        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_submitted = True

    def _rebuild_stop(self) -> float:
        avg = self._avg_entry()
        if avg <= 0.0 or not self._stop_atr.initialized:
            return 0.0
        stop = avg - float(self._stop_atr.value) * float(self.config.atr_stop_multiplier)
        return stop if stop > 0.0 else 0.0

    def _advance(self, bar: Bar) -> bool:
        """Advance all rolling state once and return the current entry signal."""
        close = bar.close.as_double()
        if self._previous_close is not None and self._previous_close > 0.0 and close > 0.0:
            self._log_returns.append(log(close / self._previous_close))
        self._previous_close = close

        self._stop_atr.handle_bar(bar)
        self._volatility_atr.handle_bar(bar)
        if self._volatility_atr.initialized:
            self._atr_values.append(float(self._volatility_atr.value))

        ready = (
            len(self._atr_values) == int(self.config.volatility_length)
            and len(self._log_returns) == int(self.config.drift_length)
        )
        if not ready:
            return False
        signal, drift = _signal_state(self._atr_values, self._log_returns, self._drifts)
        self._drifts.append(drift)
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._stop_atr.reset()
        self._volatility_atr.reset()
        self._atr_values.clear()
        self._log_returns.clear()
        self._drifts.clear()
        self._previous_close = None
        self._stop_price = 0.0
        self._entry_submitted = False
        self._exit_pending = False
        self._deferred_entry = None
