from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "rsi-linear-regression-channel"


def linear_regression_value(values: list[float]) -> float:
    """Return the least-squares line value at the newest sample."""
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
    return intercept + slope * (count - 1)


def population_standard_deviation(values: list[float]) -> float:
    """Return the population deviation used by Pine's default stdev call."""
    if not values:
        raise ValueError("Standard deviation requires at least one value")
    mean = sum(values) / len(values)
    return sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def channel_signal(
    close: float,
    rsi: float,
    basis: float,
    deviation: float,
    buy_threshold: float,
    sell_threshold: float,
) -> tuple[bool, bool]:
    """Return the source-compatible long entry and long exit conditions."""
    lower_channel = basis - deviation
    upper_channel = basis + deviation
    return (
        close <= lower_channel and rsi < buy_threshold,
        close >= upper_channel and rsi > sell_threshold,
    )


class _WilderRsi:
    """Calculate Pine-compatible RSI with Wilder smoothing after SMA seeding."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return None
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period

        if self.average_loss == 0.0:
            self.value = 100.0
        elif self.average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = None


class RsiLinearRegressionChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving representable defaults from FMZ strategy 453244."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    channel_length: PositiveInt = 100
    rsi_buy_threshold: PositiveFloat = 30.0
    rsi_sell_threshold: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.5065e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.0078e-05


class RsiLinearRegressionChannel(Strategy):
    """Run the long-only RSI and linear-regression channel rules from FMZ 453244.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The fixed 1 SOL ``quantity`` is replaced by
      the shared capital-fraction decision against the Runtime exposure snapshot
      (``order_fraction`` 7.5065e-05 = 1 SOL x 75.065 median close / (100000 x 10)).
      Added ``stop_loss_pct`` from the actual average entry on completed bars with a
      persistent exit latch; a position without a strategy position record (restart)
      is closed through the latch.
    """

    def __init__(self, config: RsiLinearRegressionChannelConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.channel_length < 2:
            raise ValueError("The channel length must be at least two")
        if config.rsi_buy_threshold >= config.rsi_sell_threshold:
            raise ValueError("The buy threshold must be less than the sell threshold")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = _WilderRsi(int(config.rsi_length))
        self.closes: deque[float] = deque(maxlen=int(config.channel_length))
        self._exit_pending = False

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

        signal = self._update_indicators(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if signal is None or self._has_pending():
            return
        enter_long, exit_long = signal
        if exit_long and in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not in_position:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _update_indicators(self, close: float) -> tuple[bool, bool] | None:
        """Update both indicators and return entry and exit flags when ready."""
        rsi = self.rsi.update(close)
        self.closes.append(close)
        if rsi is None or len(self.closes) < self.closes.maxlen:
            return None
        values = list(self.closes)
        basis = linear_regression_value(values)
        deviation = population_standard_deviation(values)
        return channel_signal(
            close,
            rsi,
            basis,
            deviation,
            float(self.config.rsi_buy_threshold),
            float(self.config.rsi_sell_threshold),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
        self.rsi.reset()
        self.closes.clear()
        self._exit_pending = False
