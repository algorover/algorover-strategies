from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


_NANOSECONDS_PER_DAY = 24 * 60 * 60 * 1_000_000_000
STRATEGY_SLUG = "dynamic-neural-rsi-trend-following-trading-strategy"


class DynamicNeuralRsiTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 40.0
    trail_stop_percent: PositiveFloat = 5.0
    waiting_period_days: PositiveInt = 10
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 49999.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicNeuralRsiTrendFollowingStrategy(Strategy):
    """Long-only SMA and RSI trend strategy with a close-based trailing stop.

    The strategy ports FMZ 478685 without adding the neural behavior suggested
    by its title because the Pine source contains only SMA, RSI, cooldown, and
    trailing-stop logic. Signals use 15-minute bar closes. The cooldown is a
    strict elapsed-time comparison, matching the source ``timeSinceExit >``
    expression.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (``order_fraction`` replaces the former
    balance-based ``notional_fraction``). The source close-based trailing stop
    (initialised ``trail_stop_percent`` below the entry-bar close and ratcheted
    up) is the loss exit. Any exit cancels open orders and reduce-only closes
    through a latch until actually flat with nothing pending; the internal long
    flag is re-synchronised with the actual position.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, exit latch and
    position-state resynchronisation.
    """

    def __init__(self, config: DynamicNeuralRsiTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.rsi_threshold >= 100.0:
            raise ValueError("rsi_threshold must be < 100")
        if not 0.1 <= config.trail_stop_percent < 100.0:
            raise ValueError("trail_stop_percent must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._is_long = False
        self._last_exit_ns: int | None = None
        self._trail_stop_price: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._is_long = self.portfolio.is_net_long(self.config.instrument_id)
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self._update_indicators(close)
        actually_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(actually_long):
            return
        if actually_long and not self._is_long:
            # Restart or late fill: protect the actual position with a fresh trail.
            self._is_long = True
            self._trail_stop_price = None
        elif self._is_long and not actually_long and not self._has_pending():
            # Entry never filled (or was closed elsewhere): no position to trail.
            self._is_long = False
            self._trail_stop_price = None
        if not self._indicators_ready():
            return

        sma_value = float(self._sma.value)
        rsi_value = float(self._rsi.value)
        buy_signal = self.entry_signal(
            close=close,
            sma_value=sma_value,
            rsi_value=rsi_value,
            rsi_threshold=float(self.config.rsi_threshold),
            can_enter=self._can_enter(int(bar.ts_event)),
        )

        if buy_signal and not self._is_long and not self._has_pending():
            if self._enter_long(close):
                self._is_long = True
                self._trail_stop_price = None

        if not self._is_long:
            return

        candidate_stop = close * (1.0 - float(self.config.trail_stop_percent) / 100.0)
        self._trail_stop_price = self.next_trail_stop(
            current_stop=self._trail_stop_price,
            candidate_stop=candidate_stop,
        )
        if self.exit_signal(close=close, sma_value=sma_value, trail_stop=self._trail_stop_price):
            self._last_exit_ns = int(bar.ts_event)
            self._is_long = False
            self._trail_stop_price = None
            self._latch_exit(True)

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

    @staticmethod
    def entry_signal(
        *,
        close: float,
        sma_value: float,
        rsi_value: float,
        rsi_threshold: float,
        can_enter: bool,
    ) -> bool:
        """Return whether the source entry predicate is true for one bar."""
        return close > sma_value and rsi_value < rsi_threshold and can_enter

    @staticmethod
    def exit_signal(*, close: float, sma_value: float, trail_stop: float) -> bool:
        """Return whether either close-based source exit predicate is true."""
        return close < trail_stop or close < sma_value

    @staticmethod
    def next_trail_stop(*, current_stop: float | None, candidate_stop: float) -> float:
        """Return the initialized or ratcheted trailing-stop price."""
        return candidate_stop if current_stop is None else max(current_stop, candidate_stop)

    def _can_enter(self, timestamp_ns: int) -> bool:
        if self._last_exit_ns is None:
            return True
        waiting_ns = int(self.config.waiting_period_days) * _NANOSECONDS_PER_DAY
        return timestamp_ns - self._last_exit_ns > waiting_ns

    def _update_indicators(self, close: float) -> None:
        self._sma.update_raw(close)
        self._rsi.update_raw(close)

    def _indicators_ready(self) -> bool:
        return self._sma.initialized and self._rsi.initialized

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._rsi.reset()
        self._is_long = False
        self._last_exit_ns = None
        self._trail_stop_price = None
        self._exit_pending = False
