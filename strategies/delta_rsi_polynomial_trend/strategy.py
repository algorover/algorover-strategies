from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


_SIGNAL_CONDITIONS = {
    "Zero-Crossing",
    "Signal Line Crossing",
    "Direction Change",
}


def _polynomial_derivative(
    values: list[float],
    degree: int,
) -> tuple[float, float]:
    """Return the fitted derivative at the newest sample and normalized RMSE.

    The modified Gram-Schmidt calculation follows the column-oriented QR flow
    in the source PineScript. Samples are ordered from oldest to newest.
    """
    rows = len(values)
    columns = degree + 1
    if rows <= degree:
        raise ValueError("The polynomial degree must be smaller than the window")

    design = [[float(index**power) for power in range(columns)] for index in range(rows)]
    q_columns: list[list[float]] = []
    upper = [[0.0 for _ in range(columns)] for _ in range(columns)]
    for column_index in range(columns):
        vector = [design[row][column_index] for row in range(rows)]
        for prior_index, q_column in enumerate(q_columns):
            projection = sum(q_column[row] * vector[row] for row in range(rows))
            upper[prior_index][column_index] = projection
            vector = [
                vector[row] - projection * q_column[row]
                for row in range(rows)
            ]
        norm = sqrt(sum(component * component for component in vector))
        if norm <= 1e-12:
            raise ValueError("The polynomial fit is singular")
        upper[column_index][column_index] = norm
        q_columns.append([component / norm for component in vector])

    projected = [
        sum(q_columns[column][row] * values[row] for row in range(rows))
        for column in range(columns)
    ]
    coefficients = [0.0 for _ in range(columns)]
    for row in range(columns - 1, -1, -1):
        remainder = projected[row] - sum(
            upper[row][column] * coefficients[column]
            for column in range(row + 1, columns)
        )
        coefficients[row] = remainder / upper[row][row]

    newest_x = rows - 1
    derivative = sum(
        power * coefficients[power] * newest_x ** (power - 1)
        for power in range(1, columns)
    )
    estimates = [
        sum(coefficients[power] * index**power for power in range(columns))
        for index in range(rows)
    ]
    mse = sum((actual - estimate) ** 2 for actual, estimate in zip(values, estimates)) / rows
    sample_mean = sum(values) / rows
    normalized_rmse = sqrt(mse) / sample_mean if sample_mean != 0.0 else float("inf")
    return derivative, normalized_rmse


def _signal_flags(
    condition: str,
    current: float,
    previous: float,
    previous_previous: float,
    signal: float,
    previous_signal: float,
) -> tuple[bool, bool]:
    """Return the bullish and bearish flags for one source condition."""
    if condition == "Zero-Crossing":
        return previous <= 0.0 < current, previous >= 0.0 > current
    if condition == "Signal Line Crossing":
        return (
            previous <= previous_signal and current > signal,
            previous >= previous_signal and current < signal,
        )
    return (
        current > previous and previous < previous_previous and previous < 0.0,
        current < previous and previous > previous_previous and previous > 0.0,
    )


class DeltaRsiPolynomialTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    polynomial_order: PositiveInt = 2
    rsi_length: PositiveInt = 21
    regression_length: PositiveInt = 21
    signal_length: PositiveInt = 9
    buy_condition: str = "Zero-Crossing"
    sell_condition: str = "Zero-Crossing"
    exit_condition: str = "Zero-Crossing"
    enable_long: bool = True
    enable_short: bool = True
    use_rmse_filter: bool = False
    rmse_threshold_pct: float = 10.0
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.21
    max_hold_bars: PositiveInt = 42
    warmup_days: PositiveInt = 9


class DeltaRsiPolynomialTrendStrategy(Strategy):
    """Bidirectional Delta-RSI polynomial oscillator strategy from FMZ 474681.

    The strategy fits a local polynomial to Wilder RSI, uses its newest-point
    derivative as momentum, and preserves the source entry and signal-exit
    choices. The source defines no price stop-loss or take-profit orders.
    A 42-signal-bar holding limit bounds exposure independently of oscillator readiness.
    """

    def __init__(self, config: DeltaRsiPolynomialTrendConfig) -> None:
        super().__init__(config)
        if config.polynomial_order >= config.regression_length:
            raise ValueError("polynomial_order must be smaller than regression_length")
        for value in (config.buy_condition, config.sell_condition, config.exit_condition):
            if value not in _SIGNAL_CONDITIONS:
                raise ValueError("Unsupported signal condition")
        if config.rmse_threshold_pct < 0.0:
            raise ValueError("rmse_threshold_pct must be non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0

        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_values: deque[float] = deque(maxlen=int(config.regression_length))
        self._previous_drsi: float | None = None
        self._previous_previous_drsi: float | None = None
        self._signal_line: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        if self._holding_limit_reached():
            return
        if signals is None:
            return
        go_long, go_short, exit_long, exit_short = signals
        was_long = self.portfolio.is_net_long(self.config.instrument_id)
        was_short = self.portfolio.is_net_short(self.config.instrument_id)
        has_pending = self._has_pending()

        if go_long and self.config.enable_long and not was_long and not has_pending:
            if was_short:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_entry(OrderSide.BUY, bar.close.as_double())
        elif go_short and self.config.enable_short and not was_short and not has_pending:
            if was_long:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_entry(OrderSide.SELL, bar.close.as_double())

        should_exit_long = was_long and exit_long and self.config.enable_long and not go_short
        should_exit_short = was_short and exit_short and self.config.enable_short and not go_long
        if should_exit_long or should_exit_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        self._rsi.update_raw(bar.close.as_double())
        if not self._rsi.initialized:
            return None
        self._rsi_values.append(float(self._rsi.value))
        if len(self._rsi_values) < int(self.config.regression_length):
            return None

        drsi, normalized_rmse = _polynomial_derivative(
            list(self._rsi_values),
            int(self.config.polynomial_order),
        )
        previous_signal = self._signal_line
        alpha = 2.0 / (int(self.config.signal_length) + 1.0)
        self._signal_line = (
            drsi
            if self._signal_line is None
            else alpha * drsi + (1.0 - alpha) * self._signal_line
        )
        if (
            self._previous_drsi is None
            or self._previous_previous_drsi is None
            or previous_signal is None
        ):
            self._previous_previous_drsi = self._previous_drsi
            self._previous_drsi = drsi
            return None

        buy_up, _ = _signal_flags(
            self.config.buy_condition,
            drsi,
            self._previous_drsi,
            self._previous_previous_drsi,
            self._signal_line,
            previous_signal,
        )
        _, sell_down = _signal_flags(
            self.config.sell_condition,
            drsi,
            self._previous_drsi,
            self._previous_previous_drsi,
            self._signal_line,
            previous_signal,
        )
        exit_up, exit_down = _signal_flags(
            self.config.exit_condition,
            drsi,
            self._previous_drsi,
            self._previous_previous_drsi,
            self._signal_line,
            previous_signal,
        )
        filter_passed = (
            not self.config.use_rmse_filter
            or normalized_rmse < self.config.rmse_threshold_pct / 100.0
        )
        self._previous_previous_drsi = self._previous_drsi
        self._previous_drsi = drsi
        return (
            buy_up and filter_passed,
            sell_down and filter_passed,
            exit_down and filter_passed,
            exit_up and filter_passed,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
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
                strategy_slug="delta-rsi-polynomial-trend", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="delta-rsi-polynomial-trend", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.config.bar_type)
