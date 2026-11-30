from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-position-sizing-entry-candle-stop-ema-crossover"


def risk_size_multiplier(
    *,
    risk_amount: float,
    close: float,
    low: float,
    budget_notional: float,
) -> float | None:
    """Return the bounded source risk-sizing multiplier in ``(0, 1]``.

    The source notional is ``risk_amount / (close - low) * close``. It is expressed
    relative to the managed budget ``initial_capital x leverage x order_fraction`` and
    capped at 1, so the budget is the per-trade maximum. ``None`` means a zero or
    negative candle range (no source size).
    """
    price_range = close - low
    if price_range <= 0.0 or close <= 0.0 or budget_notional <= 0.0:
        return None
    return min(1.0, risk_amount * close / price_range / budget_notional)


class DynamicPositionSizingEntryCandleStopEmaCrossoverConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 10
    slow_period: PositiveInt = 20
    risk_amount: PositiveFloat = 1000.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.96


class DynamicPositionSizingEntryCandleStopEmaCrossover(Strategy):
    """Long-only EMA crossover with source-defined risk sizing and candle-low stop.

    The FMZ source enters when EMA(10) crosses above EMA(20) on a bullish
    hourly candle. The source quantity is ``1000 / (close - low)`` and the
    active stop is fixed at the signal candle low. The source defines no profit
    target or opposite-signal exit.

    Strategy Refactor V3: the risk-sized notional becomes a bounded
    ``strategy_size_multiplier`` in ``(0, 1]`` of the managed budget
    ``initial_capital x leverage x order_fraction`` and passes through the shared
    decision with the Runtime snapshot (current equity, gross position, reserved
    opening orders). Stop exits (including a long position with no known stop)
    cancel open orders and close reduce-only, latching until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed bounded risk sizing and exit latch.
    """

    def __init__(
        self,
        config: DynamicPositionSizingEntryCandleStopEmaCrossoverConfig,
    ) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_period))
        self._slow = ExponentialMovingAverage(int(config.slow_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._stop_price = 0.0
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
            self._advance(
                open_price=data.open.as_double(),
                close=data.close.as_double(),
                trade=False,
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exiting = False
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            self._stop_price = 0.0
            exiting = self._latch_exit(is_long)
            is_long = False

        close = bar.close.as_double()
        low = bar.low.as_double()
        long_signal = self._advance(
            open_price=bar.open.as_double(),
            close=close,
            trade=True,
        )
        if exiting or not long_signal:
            return

        # Pine updates the exit stop on every qualifying signal, even when its
        # default pyramiding rule ignores an additional entry.
        self._stop_price = low
        if is_long or self._has_pending():
            return
        self._enter(close=close, low=low)

    def _advance(self, *, open_price: float, close: float, trade: bool) -> bool:
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)

        initialized = self._fast.initialized and self._slow.initialized
        long_signal = False
        if initialized:
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            if trade and previous_fast is not None and previous_slow is not None:
                long_signal = self._is_long_signal(
                    previous_fast=previous_fast,
                    previous_slow=previous_slow,
                    fast=fast,
                    slow=slow,
                    open_price=open_price,
                    close=close,
                )
            self._previous_fast = fast
            self._previous_slow = slow
        return long_signal

    @staticmethod
    def _is_long_signal(
        *,
        previous_fast: float,
        previous_slow: float,
        fast: float,
        slow: float,
        open_price: float,
        close: float,
    ) -> bool:
        """Return the source crossover and bullish-candle decision."""
        crossed_above = previous_fast <= previous_slow and fast > slow
        return crossed_above and close > open_price

    def _stop_hit(self, low: float) -> bool:
        # A long position without a known candle-low stop (for example after a
        # restart) is closed rather than held unprotected.
        return self._stop_price <= 0.0 or low <= self._stop_price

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, *, close: float, low: float) -> None:
        c = self.config
        multiplier = risk_size_multiplier(
            risk_amount=float(c.risk_amount),
            close=close,
            low=low,
            budget_notional=float(c.initial_capital) * float(c.leverage) * float(c.order_fraction),
        )
        if multiplier is None:
            return
        quantity = self._quantity(close, size_multiplier=multiplier)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float, size_multiplier: float = 1.0):
        """Size one opening order from the Runtime snapshot with a bounded multiplier."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=min(1.0, float(size_multiplier)),
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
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
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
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
                "strategy_size_multiplier": min(1.0, float(size_multiplier)),
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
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
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._stop_price = 0.0
        self._exit_pending = False
