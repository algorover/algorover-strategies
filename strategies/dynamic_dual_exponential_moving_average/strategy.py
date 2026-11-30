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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "dynamic-dual-exponential-moving-average"


class DynamicDualExponentialMovingAverageConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: PositiveFloat = 10000.0
    risk_percent: PositiveFloat = 1.0
    long_length: PositiveInt = 12
    short_length: PositiveInt = 9
    signal_length: PositiveInt = 12
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0076


class DynamicDualExponentialMovingAverage(Strategy):
    """Trade long-only TSI signal-line crossovers from FMZ strategy 441134.

    The Pine source calculates a risk amount but never passes it to an order.
    Pine therefore uses its default fixed order quantity of one unit. The
    ``risk_percent`` input remains configurable to preserve the source
    interface but does not size orders.

    Managed runtime contract: one long netting position. Openings are sized by
    the shared capital-fraction decision (``order_fraction`` defaults to the
    legacy one-unit notional) against the Runtime exposure snapshot. A
    migration-added percent stop from the actual average fill
    (``stop_loss_pct``, checked on completed bars) cancels orders and latches
    reduce-only closes until actually flat.
    """

    def __init__(self, config: DynamicDualExponentialMovingAverageConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in (0, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pc_smooth1 = ExponentialMovingAverage(int(config.long_length))
        self._pc_smooth2 = ExponentialMovingAverage(int(config.short_length))
        self._abs_smooth1 = ExponentialMovingAverage(int(config.long_length))
        self._abs_smooth2 = ExponentialMovingAverage(int(config.short_length))
        self._tsi_signal = ExponentialMovingAverage(int(config.signal_length))
        self._prev_close: float | None = None
        self._prev_tsi: float | None = None
        self._prev_signal: float | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        enter_long, exit_long = self._advance(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(is_long)
            return
        if self._has_pending() or (not enter_long and not exit_long):
            return

        if enter_long and not is_long:
            self._enter_long(bar.close.as_double())
        elif exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, close: float) -> tuple[bool, bool]:
        """Advance the TSI calculation and return (enter_long, exit_long)."""
        previous_close = self._prev_close
        self._prev_close = close
        if previous_close is None:
            return False, False

        price_change = close - previous_close
        self._pc_smooth1.update_raw(price_change)
        if self._pc_smooth1.initialized:
            self._pc_smooth2.update_raw(self._pc_smooth1.value)
        self._abs_smooth1.update_raw(abs(price_change))
        if self._abs_smooth1.initialized:
            self._abs_smooth2.update_raw(self._abs_smooth1.value)
        if not self._pc_smooth2.initialized or not self._abs_smooth2.initialized:
            return False, False

        denominator = float(self._abs_smooth2.value)
        tsi_value = 0.0 if denominator == 0.0 else 100.0 * self._pc_smooth2.value / denominator
        self._tsi_signal.update_raw(tsi_value)
        if not self._tsi_signal.initialized:
            return False, False

        signal_value = float(self._tsi_signal.value)
        result = self._cross_signals(
            self._prev_tsi,
            self._prev_signal,
            float(tsi_value),
            signal_value,
        )
        self._prev_tsi = float(tsi_value)
        self._prev_signal = signal_value
        return result

    @staticmethod
    def _cross_signals(
        previous_tsi: float | None,
        previous_signal: float | None,
        tsi_value: float,
        signal_value: float,
    ) -> tuple[bool, bool]:
        """Return Pine-compatible upward and downward crossover flags."""
        if previous_tsi is None or previous_signal is None:
            return False, False
        enter_long = tsi_value > signal_value and previous_tsi <= previous_signal
        exit_long = tsi_value < signal_value and previous_tsi >= previous_signal
        return enter_long, exit_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or self._open_positions():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self._pc_smooth1.reset()
        self._pc_smooth2.reset()
        self._abs_smooth1.reset()
        self._abs_smooth2.reset()
        self._tsi_signal.reset()
        self._prev_close = None
        self._prev_tsi = None
        self._prev_signal = None
        self._exit_pending = False
