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

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Ema:
    """Calculate a Pine-compatible EMA seeded with an SMA."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value

        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class _Dema:
    """Calculate DEMA as two times EMA minus the EMA of EMA."""

    def __init__(self, period: int) -> None:
        self._ema = _Ema(period)
        self._ema_of_ema = _Ema(period)

    def update(self, value: float) -> float | None:
        ema = self._ema.update(value)
        if ema is None:
            return None
        ema_of_ema = self._ema_of_ema.update(ema)
        if ema_of_ema is None:
            return None
        return 2.0 * ema - ema_of_ema


class DemaDoubleExponentialMovingAverageStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 32
    slow_period: PositiveInt = 2
    pyramiding: PositiveInt = 10
    initial_capital: PositiveFloat = 1000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.23
    max_hold_bars: PositiveInt = 84
    warmup_days: PositiveInt = 6


class DemaDoubleExponentialMovingAverageStrategy(Strategy):
    """Reverse a managed capital-fraction position when the source DEMA lines cross.

    The FMZ source names the 32-period line ``fast`` and the 2-period line
    ``slow``. Those names and defaults remain unchanged. A long signal occurs
    when the source ``slow`` line crosses above the source ``fast`` line; the
    opposite cross produces a short signal. The source defines no stop-loss or
    take-profit behavior.
    """

    def __init__(self, config: DemaDoubleExponentialMovingAverageStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _Dema(int(config.fast_period))
        self._slow = _Dema(int(config.slow_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._advance(bar.close.as_double())
        if self._holding_limit_reached():
            return
        if not long_signal and not short_signal:
            return
        if self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_market(OrderSide.BUY, bar.close.as_double())
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_market(OrderSide.SELL, bar.close.as_double())

    def _advance(self, close: float) -> tuple[bool, bool]:
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        long_signal, short_signal = self._cross_signals(
            self._previous_fast,
            self._previous_slow,
            fast,
            slow,
        )
        if fast is not None:
            self._previous_fast = fast
        if slow is not None:
            self._previous_slow = slow
        return long_signal, short_signal

    @staticmethod
    def _cross_signals(
        previous_fast: float | None,
        previous_slow: float | None,
        fast: float | None,
        slow: float | None,
    ) -> tuple[bool, bool]:
        """Return ``(long_signal, short_signal)`` for the two source lines."""
        if previous_fast is None or previous_slow is None or fast is None or slow is None:
            return False, False
        long_signal = previous_slow <= previous_fast and slow > fast
        short_signal = previous_slow >= previous_fast and slow < fast
        return long_signal, short_signal

    def _submit_market(self, side: OrderSide, price: float) -> None:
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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug="dema-double-exponential-moving-average-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-double-exponential-moving-average-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._fast = _Dema(int(self.config.fast_period))
        self._slow = _Dema(int(self.config.slow_period))
        self._previous_fast = None
        self._previous_slow = None
