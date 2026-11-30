from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _cross_signals(previous: float, current: float, threshold: float) -> tuple[bool, bool]:
    """Return the Pine-compatible crossover and crossunder flags."""
    return previous <= threshold < current, previous >= threshold > current


STRATEGY_SLUG = "rsi-sma-momentum-crossover"


class RsiSmaMomentumCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 3
    rsi_sma_length: PositiveInt = 21
    momentum_sma_length: PositiveInt = 13
    threshold: float = 0.0
    use_ema_filter: bool = False
    ema_filter_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00077


class RsiSmaMomentumCrossover(Strategy):
    """Long-only RSI-minus-SMA momentum crossover strategy.

    FMZ strategy 440720 calculates Wilder RSI, subtracts its simple moving
    average, and smooths that difference with another simple moving average.
    A crossover above the threshold opens one long position; a crossunder
    closes it. The optional source EMA filter applies only to entries.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed ``order_quantity`` of 1 unit is mapped to
    ``order_fraction``). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar's low breaches the percentage below the actual
    average entry price (rebuilt from the cache after a restart); a short or a net
    position without a strategy position record is closed. Stop exits latch (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: RsiSmaMomentumCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_values: deque[float] = deque(maxlen=int(config.rsi_sma_length))
        self._delta_values: deque[float] = deque(maxlen=int(config.momentum_sma_length))
        self._ema_seed: deque[float] = deque(maxlen=int(config.ema_filter_length))
        self._ema_value: float | None = None
        self._previous_momentum: float | None = None
        self._exit_pending = False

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        previous = self._previous_momentum
        current = self._advance(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        # Long-only: a short is closed; a long is checked against the loss exit.
        stop_hit = in_position and (not is_long or self._stop_hit(bar.low.as_double()))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if previous is None or current is None:
            return

        crossed_above, crossed_below = _cross_signals(
            previous,
            current,
            self.config.threshold,
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        filter_passes = (
            not self.config.use_ema_filter
            or (self._ema_value is not None and bar.close.as_double() > self._ema_value)
        )

        if crossed_above and filter_passes and not is_long and not self._has_pending_order():
            self._enter_long(bar.close.as_double())
        elif crossed_below and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_order():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, close: float) -> float | None:
        """Advance all source indicators and return the smoothed RSI delta."""
        self._advance_ema(close)
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None

        self._rsi_values.append(float(self._rsi.value))
        if len(self._rsi_values) < self._rsi_values.maxlen:
            return None
        rsi_sma = sum(self._rsi_values) / len(self._rsi_values)
        self._delta_values.append(float(self._rsi.value) - rsi_sma)
        if len(self._delta_values) < self._delta_values.maxlen:
            return None

        momentum = sum(self._delta_values) / len(self._delta_values)
        self._previous_momentum = momentum
        return momentum

    def _advance_ema(self, close: float) -> None:
        """Advance the optional EMA using an SMA seed after its full window."""
        if self._ema_value is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == self._ema_seed.maxlen:
                self._ema_value = sum(self._ema_seed) / len(self._ema_seed)
            return
        alpha = 2.0 / (int(self.config.ema_filter_length) + 1.0)
        self._ema_value = alpha * close + (1.0 - alpha) * self._ema_value

    def _has_pending_order(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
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

    def on_reset(self) -> None:
        self._rsi.reset()
        self._rsi_values.clear()
        self._delta_values.clear()
        self._ema_seed.clear()
        self._ema_value = None
        self._previous_momentum = None
        self._exit_pending = False
