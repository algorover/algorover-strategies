from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-linear-regression-dual-signal"


STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


def _validate_managed(config) -> None:
    """Reject configurations that break the static V3 sizing invariants."""
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction must not exceed max_total_exposure_fraction")


def _validate_stop(value: float, name: str = "stop_loss_pct") -> None:
    if not STOP_LOSS_PCT_MIN <= float(value) <= STOP_LOSS_PCT_MAX:
        raise ValueError(f"{name} must be within [{STOP_LOSS_PCT_MIN}, {STOP_LOSS_PCT_MAX}]")


MovingAverageMethod = Literal["EMA", "SMA", "WMA", "TEMA"]
LinearRegressionSelector = Literal["Price Above Linear", "Rising Linear", "Both"]


def linear_regression(values: list[float]) -> tuple[float, float]:
    """Return the fitted value at the newest sample and the regression slope."""
    count = len(values)
    if count < 2:
        raise ValueError("Linear regression requires at least two values")
    x_mean = (count - 1) / 2.0
    y_mean = sum(values) / count
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    slope = sum(
        (index - x_mean) * (value - y_mean)
        for index, value in enumerate(values)
    ) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (count - 1), slope


def linear_regression_signal(
    selector: LinearRegressionSelector,
    close: float,
    line: float,
    slope: float,
    previous_slope: float,
    *,
    buy: bool,
) -> bool:
    """Return the Pine-compatible linear-regression entry or exit condition."""
    if buy:
        if selector == "Price Above Linear":
            return close > line
        if selector == "Rising Linear":
            return slope > 0.0 and slope > previous_slope
        return close > line and slope > 0.0

    if selector == "Price Above Linear":
        return close < line
    if selector == "Rising Linear":
        return slope < 0.0 and slope < previous_slope
    return close < line and slope < 0.0


def combine_signals(first_enabled: bool, first: bool, second_enabled: bool, second: bool) -> bool:
    """Combine enabled signals with AND for two indicators and OR otherwise."""
    if first_enabled and second_enabled:
        return first and second
    return (first_enabled and first) or (second_enabled and second)


def protective_exit_reason(
    high: float,
    low: float,
    take_profit_price: float,
    stop_loss_price: float,
) -> Literal["STOP_LOSS", "TAKE_PROFIT"] | None:
    """Return the prior bar-close protective level touched by the current bar."""
    if low <= stop_loss_price:
        return "STOP_LOSS"
    if high >= take_profit_price:
        return "TAKE_PROFIT"
    return None


class _SeededEma:
    """Calculate an EMA seeded by the first sample, matching Pine behavior."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _MovingAverage:
    """Calculate one supported Pine moving-average method."""

    def __init__(self, period: int, method: MovingAverageMethod) -> None:
        self.period = period
        self.method = method
        self.samples: deque[float] = deque(maxlen=period)
        self.ema = _SeededEma(period)
        self.tema_second = _SeededEma(period)
        self.tema_third = _SeededEma(period)

    def update(self, value: float) -> float | None:
        if self.method == "EMA":
            return self.ema.update(value)
        if self.method == "TEMA":
            first = self.ema.update(value)
            if first is None:
                return None
            second = self.tema_second.update(first)
            if second is None:
                return None
            third = self.tema_third.update(second)
            if third is None:
                return None
            return 3.0 * (first - second) + third

        self.samples.append(value)
        if len(self.samples) < self.period:
            return None
        if self.method == "SMA":
            return sum(self.samples) / self.period
        denominator = self.period * (self.period + 1) / 2.0
        return sum(weight * sample for weight, sample in enumerate(self.samples, 1)) / denominator

    def reset(self) -> None:
        self.samples.clear()
        self.ema.reset()
        self.tema_second.reset()
        self.tema_third.reset()


class _Macd:
    """Calculate MACD and expose crossover state for the selected MA method."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        method: MovingAverageMethod,
    ) -> None:
        self.fast = _MovingAverage(fast_period, method)
        self.slow = _MovingAverage(slow_period, method)
        self.signal = _MovingAverage(signal_period, method)
        self.macd: float | None = None
        self.signal_value: float | None = None
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None

    @property
    def initialized(self) -> bool:
        return self.previous_macd is not None and self.previous_signal is not None

    def update(self, close: float) -> None:
        fast = self.fast.update(close)
        slow = self.slow.update(close)
        if fast is None or slow is None:
            return
        macd = fast - slow
        signal_value = self.signal.update(macd)
        if signal_value is None:
            return
        if self.macd is not None and self.signal_value is not None:
            self.previous_macd = self.macd
            self.previous_signal = self.signal_value
        self.macd = macd
        self.signal_value = signal_value

    def crossover(self) -> bool:
        assert self.macd is not None and self.signal_value is not None
        assert self.previous_macd is not None and self.previous_signal is not None
        return self.previous_macd <= self.previous_signal and self.macd > self.signal_value

    def crossunder(self) -> bool:
        assert self.macd is not None and self.signal_value is not None
        assert self.previous_macd is not None and self.previous_signal is not None
        return self.previous_macd >= self.previous_signal and self.macd < self.signal_value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.macd = None
        self.signal_value = None
        self.previous_macd = None
        self.previous_signal = None


class MacdLinearRegressionDualSignalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving representable defaults from FMZ strategy 474684."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 9
    macd_method: MovingAverageMethod = "EMA"
    linear_regression_period: PositiveInt = 24
    linear_regression_selector: LinearRegressionSelector = "Rising Linear"
    use_macd_entry: bool = True
    use_linear_regression_entry: bool = True
    use_macd_exit: bool = True
    use_linear_regression_exit: bool = True
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 0.10
    warmup_days: PositiveInt = 2
    entry_stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00223221


class MacdLinearRegressionDualSignal(Strategy):
    """Run the long-only MACD and linear-regression rules from FMZ 474684.

    Managed runtime contract (Strategy Refactor V3): one long position, no adds. The
    source fixed 1-contract entry is mapped to ``order_fraction`` of ``initial_capital x
    leverage`` (1 ETH at the benchmark-window median close, venue leverage 10) and sized
    by the shared capital-fraction decision with the Runtime exposure snapshot. The
    source protective levels are re-anchored to every bar close, so V3 adds
    ``entry_stop_loss_pct`` from the actual average fill. Loss, protective and signal
    exits cancel open orders and latch reduce-only closes until actually flat.
    """

    def __init__(self, config: MacdLinearRegressionDualSignalConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast period must be less than the slow period")
        if config.linear_regression_period < 2:
            raise ValueError("The linear regression period must be at least two")
        _validate_managed(config)
        if not 0.01 <= float(config.stop_loss_pct) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_pct must be within [0.01, 99.99]")
        _validate_stop(config.entry_stop_loss_pct, "entry_stop_loss_pct")

        self.instrument: Instrument | None = None
        self.macd = _Macd(
            int(config.fast_period),
            int(config.slow_period),
            int(config.signal_period),
            config.macd_method,
        )
        self.closes: deque[float] = deque(maxlen=int(config.linear_regression_period))
        self.previous_slope: float | None = None
        self.exit_levels: tuple[float, float] | None = None
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        signal = self._update_indicators(close)
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit()
            return

        position = self._open_position()
        if position is not None and self.exit_levels is not None:
            take_profit_price, stop_loss_price = self.exit_levels
            if protective_exit_reason(
                bar.high.as_double(),
                bar.low.as_double(),
                take_profit_price,
                stop_loss_price,
            ) is not None:
                self._latch_exit()
                return

        entered = False
        if signal is not None:
            buy_signal, sell_signal = signal
            if sell_signal and position is not None:
                self._latch_exit()
                return
            if buy_signal and position is None:
                entered = self._enter(OrderSide.BUY, close)

        position = self._open_position()
        if position is not None or entered:
            self.exit_levels = (
                close * (1.0 + float(self.config.take_profit_pct) / 100.0),
                close * (1.0 - float(self.config.stop_loss_pct) / 100.0),
            )
        elif not self._has_pending():
            self.exit_levels = None

    def _update_indicators(self, close: float) -> tuple[bool, bool] | None:
        """Update indicators and return the combined entry and exit signals."""
        self.macd.update(close)
        self.closes.append(close)
        if not self.macd.initialized or len(self.closes) < self.closes.maxlen:
            return None

        line, slope = linear_regression(list(self.closes))
        if self.previous_slope is None:
            self.previous_slope = slope
            return None
        lr_buy = linear_regression_signal(
            self.config.linear_regression_selector,
            close,
            line,
            slope,
            self.previous_slope,
            buy=True,
        )
        lr_sell = linear_regression_signal(
            self.config.linear_regression_selector,
            close,
            line,
            slope,
            self.previous_slope,
            buy=False,
        )
        buy_signal = combine_signals(
            self.config.use_macd_entry,
            self.macd.crossover(),
            self.config.use_linear_regression_entry,
            lr_buy,
        )
        sell_signal = combine_signals(
            self.config.use_macd_exit,
            self.macd.crossunder(),
            self.config.use_linear_regression_exit,
            lr_sell,
        )
        self.previous_slope = slope
        return buy_signal, sell_signal

    def _open_position(self):
        """Return the current strategy position, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, checked on completed bars.

        A net position without a strategy position record (e.g. after a restart) has no
        recoverable entry, so it is treated as hit and closed rather than left unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.entry_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _enter(self, side: OrderSide, price: float) -> bool:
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
        self.macd.reset()
        self.closes.clear()
        self.previous_slope = None
        self.exit_levels = None
        self._exit_pending = False
