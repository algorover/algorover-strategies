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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-fibonacci-downtrend"

def calculate_fibonacci_levels(
    upper_values: list[float],
    lower_values: list[float],
) -> tuple[float, float]:
    """Return the rolling high and the source 0.764 retracement level."""
    high_f = max(upper_values)
    low_f = min(lower_values)
    l236 = high_f - 0.236 * (high_f - low_f)
    return high_f, l236


def evaluate_signal(
    *,
    previous_close: float,
    current_close: float,
    ema21: float,
    ema55: float,
    previous_ema200: float,
    ema200: float,
    high_f: float,
    l236: float,
    short_is_profitable: bool,
) -> tuple[bool, bool]:
    """Return the source-compatible short entry and exit signals."""
    short_condition = previous_close < high_f and ema21 < ema55
    crossed_above_ema200 = previous_close <= previous_ema200 and current_close > ema200
    take_profit = crossed_above_ema200 and short_is_profitable
    risk_exit = previous_close > l236 and not short_condition
    return short_condition, take_profit or risk_exit


class EmaFibonacciDowntrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 9
    medium_ema_period: PositiveInt = 21
    trend_ema_period: PositiveInt = 55
    exit_ema_period: PositiveInt = 200
    fib_length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaFibonacciDowntrend(Strategy):
    """Trade the FMZ short-only EMA and adaptive Fibonacci rules.

    The rolling Fibonacci range is formed from the larger and smaller values
    of the 9-period and 55-period EMAs. The source's plotting-only offset and
    show-last inputs do not affect signals and are intentionally omitted.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the source's 100% equity sizing maps to order_fraction 1.0
    of initial_capital, rejected while current equity is below that budget). A percent
    stop from the actual average entry price (``avg_px_open``) is checked on every
    completed bar, including after a restart; a net short without a strategy position
    record is closed. A stop hit cancels open orders and latches reduce-only closing
    until flat with nothing pending; no entry happens on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop from the actual
    fill and exit latch.
    """

    def __init__(self, config: EmaFibonacciDowntrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema9 = ExponentialMovingAverage(int(config.fast_ema_period))
        self._ema21 = ExponentialMovingAverage(int(config.medium_ema_period))
        self._ema55 = ExponentialMovingAverage(int(config.trend_ema_period))
        self._ema200 = ExponentialMovingAverage(int(config.exit_ema_period))
        self._upper_values: deque[float] = deque(maxlen=int(config.fib_length))
        self._lower_values: deque[float] = deque(maxlen=int(config.fib_length))
        self._previous_close: float | None = None
        self._previous_ema200: float | None = None
        self._entry_reference: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_short:
            self._entry_reference = None

        enter_short, exit_short = self._advance(bar, trade=True, is_short=is_short)
        if self._exit_pending or (is_short and self._stop_hit(bar.high.as_double())):
            if self._latch_exit(is_short):
                return
            is_short = False
        if self._has_pending():
            return
        if is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_short and enter_short and not exit_short:
            self._enter_short(bar.close.as_double())

    def _stop_hit(self, high: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return high * 100.0 >= entry * (100.0 + float(self.config.stop_loss_pct))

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
        self._entry_reference = None
        return False

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
        is_short: bool = False,
    ) -> tuple[bool, bool]:
        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_ema200 = self._previous_ema200

        self._ema9.update_raw(close)
        self._ema21.update_raw(close)
        self._ema55.update_raw(close)
        self._ema200.update_raw(close)

        ema9 = float(self._ema9.value)
        ema55 = float(self._ema55.value)
        self._upper_values.append(max(ema55, ema9))
        self._lower_values.append(min(ema55, ema9))

        signals = (False, False)
        indicators_ready = (
            self._ema9.initialized
            and self._ema21.initialized
            and self._ema55.initialized
            and self._ema200.initialized
            and len(self._upper_values) == int(self.config.fib_length)
        )
        if trade and previous_close is not None and previous_ema200 is not None and indicators_ready:
            high_f, l236 = calculate_fibonacci_levels(
                list(self._upper_values),
                list(self._lower_values),
            )
            signals = evaluate_signal(
                previous_close=previous_close,
                current_close=close,
                ema21=float(self._ema21.value),
                ema55=ema55,
                previous_ema200=previous_ema200,
                ema200=float(self._ema200.value),
                high_f=high_f,
                l236=l236,
                short_is_profitable=(
                    is_short
                    and self._entry_reference is not None
                    and close <= self._entry_reference
                ),
            )

        self._previous_close = close
        self._previous_ema200 = float(self._ema200.value)
        return signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_short(self, reference_price: float) -> bool:
        quantity = self._qty(reference_price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
            ),
        )
        self._entry_reference = reference_price
        return True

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
        self._ema9.reset()
        self._ema21.reset()
        self._ema55.reset()
        self._ema200.reset()
        self._upper_values.clear()
        self._lower_values.clear()
        self._previous_close = None
        self._previous_ema200 = None
        self._entry_reference = None
        self._exit_pending = False
