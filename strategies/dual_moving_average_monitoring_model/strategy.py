from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SOURCE_START_NS = 1_640_995_200_000_000_000
STRATEGY_SLUG = "dual-moving-average-monitoring-model"


class DualMovingAverageMonitoringModelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_fast_period: PositiveInt = 8
    trend_slow_period: PositiveInt = 26
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    long_trail_percent: float = 3.0
    short_trail_percent: float = 1.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DualMovingAverageMonitoringModel(Strategy):
    """Long-only dual EMA and MACD crossover strategy from FMZ 429497.

    The source runs on one-hour close bars. It enters when the 8-period EMA is
    above the 26-period EMA and MACD crosses above its signal line. Its active
    long stop is promoted after each completed bar to three percent below that
    close and never moves down. The short trailing input is retained because it
    is an FMZ input, although the source contains no short entry.

    Strategy Refactor V3 (2026-09-25): the long entry is sized by the shared
    managed capital fraction with the Runtime exposure snapshot. A trailing-stop
    hit latches a reduce-only close (cancelling open orders) until the position
    is actually flat with no pending orders; an unexpected short is closed
    reduce-only before any long entry is considered.
    """

    def __init__(self, config: DualMovingAverageMonitoringModelConfig) -> None:
        super().__init__(config)
        if int(config.trend_fast_period) >= int(config.trend_slow_period):
            raise ValueError("trend_fast_period must be less than trend_slow_period")
        if int(config.macd_fast_period) >= int(config.macd_slow_period):
            raise ValueError("macd_fast_period must be less than macd_slow_period")
        if not 0.001 <= float(config.long_trail_percent) < 100.0:
            raise ValueError("long_trail_percent must be in [0.001, 100)")
        if not 0.0 <= float(config.short_trail_percent) <= 100.0:
            raise ValueError("short_trail_percent must be between 0 and 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._trend_fast = ExponentialMovingAverage(int(config.trend_fast_period))
        self._trend_slow = ExponentialMovingAverage(int(config.trend_slow_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_period))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_period))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_period))
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._long_stop_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_signal = self._advance(bar)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        # The exit latch runs before readiness/pending checks so it keeps closing.
        if self._exit_pending:
            self._latch_exit(is_long or is_short)
            return
        if entry_signal is None or self._has_pending():
            return

        close = bar.close.as_double()

        if is_long:
            stop_hit, next_stop = self.evaluate_long_trailing_stop(
                active_stop=self._long_stop_price,
                bar_low=bar.low.as_double(),
                bar_close=close,
                trail_percent=float(self.config.long_trail_percent),
            )
            if stop_hit:
                self._long_stop_price = 0.0
                self._latch_exit(True)
            else:
                self._long_stop_price = next_stop
            return

        self._long_stop_price = 0.0
        if is_short:
            # Long-only source: never open while an opposite position is still open.
            self._latch_exit(True)
            return
        if entry_signal and bar.ts_event >= SOURCE_START_NS:
            self._enter_long(close)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(self, bar: Bar) -> bool | None:
        """Advance indicators and return the completed-bar entry decision."""
        close = bar.close.as_double()
        self._trend_fast.update_raw(close)
        self._trend_slow.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        if not (
            self._trend_fast.initialized
            and self._trend_slow.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            return None

        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None

        signal = float(self._macd_signal.value)
        crossed_up = self.crossed_above(
            previous_left=self._previous_macd,
            previous_right=self._previous_signal,
            current_left=macd,
            current_right=signal,
        )
        self._previous_macd = macd
        self._previous_signal = signal
        return float(self._trend_fast.value) > float(self._trend_slow.value) and crossed_up

    @staticmethod
    def crossed_above(
        *,
        previous_left: float | None,
        previous_right: float | None,
        current_left: float,
        current_right: float,
    ) -> bool:
        """Match Pine crossover: current left is above after not being above."""
        return (
            previous_left is not None
            and previous_right is not None
            and current_left > current_right
            and previous_left <= previous_right
        )

    @staticmethod
    def evaluate_long_trailing_stop(
        *,
        active_stop: float,
        bar_low: float,
        bar_close: float,
        trail_percent: float,
    ) -> tuple[bool, float]:
        """Return stop-hit state and the non-decreasing stop for the next bar.

        The stop active before the bar is checked first. If it survives, the
        completed close promotes the stop for subsequent bar processing.
        """
        if active_stop > 0.0 and bar_low <= active_stop:
            return True, active_stop
        candidate = bar_close * (1.0 - trail_percent * 0.01)
        return False, max(active_stop, candidate)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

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
        self._exit_pending = False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
