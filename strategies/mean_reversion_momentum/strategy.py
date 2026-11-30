from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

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

STRATEGY_SLUG = "mean-reversion-momentum"


@dataclass(frozen=True)
class SignalState:
    """Return the initialized indicator levels and source trading signals."""

    z_score: float
    exit_level: float
    trend_level: float
    enter_long: bool
    enter_short: bool
    exit_long: bool
    exit_short: bool


def simple_average(values: list[float], period: int) -> float | None:
    """Return the latest simple average, or None before initialization."""
    if period <= 0 or len(values) < period:
        return None
    return sum(values[-period:]) / period


def population_standard_deviation(values: list[float], period: int) -> float | None:
    """Return Pine-compatible population deviation for the latest window."""
    average = simple_average(values, period)
    if average is None:
        return None
    window = values[-period:]
    return sqrt(sum((value - average) ** 2 for value in window) / period)


def linear_regression(values: list[float], period: int) -> float | None:
    """Return the zero-offset least-squares line at the latest sample."""
    if period <= 0 or len(values) < period:
        return None
    window = values[-period:]
    if period == 1:
        return window[0]
    x_average = (period - 1) / 2.0
    y_average = sum(window) / period
    denominator = sum((index - x_average) ** 2 for index in range(period))
    slope = sum(
        (index - x_average) * (value - y_average)
        for index, value in enumerate(window)
    ) / denominator
    intercept = y_average - slope * x_average
    return intercept + slope * (period - 1)


def evaluate_signals(
    source_values: list[float],
    close_values: list[float],
    *,
    lookback: int,
    upper_threshold: float,
    lower_threshold: float,
    exit_mode: str,
    exit_length: int,
    trend_length: int,
    trend_filter: str,
    trade_mode: str,
) -> SignalState | None:
    """Evaluate the source entry and moving-average or regression exits."""
    regression = linear_regression(source_values, lookback)
    deviation = population_standard_deviation(source_values, lookback)
    trend_level = simple_average(close_values, trend_length)
    if exit_mode == "MA":
        exit_level = simple_average(close_values, exit_length)
    elif exit_mode == "LR":
        exit_level = linear_regression(close_values, exit_length)
    else:
        return None
    if regression is None or deviation is None or trend_level is None or exit_level is None:
        return None
    if deviation == 0.0:
        return None

    close = close_values[-1]
    z_score = (source_values[-1] - regression) / deviation
    if trend_filter == "Above":
        trend_allowed = close > trend_level
    elif trend_filter == "Below":
        trend_allowed = close < trend_level
    elif trend_filter == "Don't Include":
        trend_allowed = True
    else:
        return None

    long_enabled = trade_mode in {"Both", "Long Only"}
    short_enabled = trade_mode in {"Both", "Short Only"}
    return SignalState(
        z_score=z_score,
        exit_level=exit_level,
        trend_level=trend_level,
        enter_long=(
            long_enabled
            and trend_allowed
            and z_score < lower_threshold
            and close < exit_level
        ),
        enter_short=(
            short_enabled
            and trend_allowed
            and z_score > upper_threshold
            and close > exit_level
        ),
        exit_long=close > exit_level,
        exit_short=close < exit_level,
    )


def protective_exit_triggered(
    *,
    is_long: bool,
    entry_price: float,
    current_close: float,
    bar_high: float,
    bar_low: float,
    profit_target_enabled: bool,
    profit_target_pct: float,
    stop_loss_enabled: bool,
    stop_loss_pct: float,
) -> bool:
    """Match Pine profit and loss tick distances against the completed bar."""
    profit_distance = current_close * profit_target_pct * 0.01
    loss_distance = current_close * abs(stop_loss_pct) * 0.01
    if is_long:
        profit_hit = profit_target_enabled and bar_high >= entry_price + profit_distance
        loss_hit = stop_loss_enabled and bar_low <= entry_price - loss_distance
    else:
        profit_hit = profit_target_enabled and bar_low <= entry_price - profit_distance
        loss_hit = stop_loss_enabled and bar_high >= entry_price + loss_distance
    return profit_hit or loss_hit


class MeanReversionMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 432235."""

    instrument_id: InstrumentId
    bar_type: BarType
    trade_mode: str = "Both"
    lookback: PositiveInt = 10
    upper_threshold: PositiveFloat = 1.0
    lower_threshold: float = -1.0
    source: str = "close"
    exit_mode: str = "MA"
    exit_length: PositiveInt = 10
    trend_length: PositiveInt = 200
    trend_filter: str = "Above"
    profit_target_enabled: bool = True
    profit_target_pct: PositiveFloat = 1.0
    stop_loss_enabled: bool = True
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.007336


class MeanReversionMomentum(Strategy):
    """Trade mean-reversion entries with momentum, trend, and risk exits.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy fixed 1 HYPE mapped to an
    order fraction at the benchmark-window median price). The source one-order netting
    reversal (position + quantity) is replaced by a reduce-only close first; the new
    entry is deferred until ``on_position_closed`` proves the account flat with no
    pending orders. The source percentage stop (distance ``close x stop_loss_pct``
    from the actual average entry) must stay enabled; ``stop_loss_pct`` is now a positive
    magnitude (the source applied ``abs``). Profit/stop exits latch (cancel open orders,
    keep closing reduce-only) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    mandatory positive stop and exit latch.
    """

    def __init__(self, config: MeanReversionMomentumConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not config.stop_loss_enabled:
            raise ValueError("stop_loss_enabled must be true (the stop is the loss exit)")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._source_values: list[float] = []
        self._close_values: list[float] = []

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
            self._append_values(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._append_values(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        position = positions[0] if positions else None
        if self._exit_pending and self._latch_exit(position is not None):
            return
        signals = evaluate_signals(
            self._source_values,
            self._close_values,
            lookback=int(self.config.lookback),
            upper_threshold=float(self.config.upper_threshold),
            lower_threshold=float(self.config.lower_threshold),
            exit_mode=self.config.exit_mode,
            exit_length=int(self.config.exit_length),
            trend_length=int(self.config.trend_length),
            trend_filter=self.config.trend_filter,
            trade_mode=self.config.trade_mode,
        )
        if signals is None:
            return

        close = bar.close.as_double()
        if position is None:
            if self._has_pending():
                return
            if signals.enter_long:
                self._enter(OrderSide.BUY, close)
            elif signals.enter_short:
                self._enter(OrderSide.SELL, close)
            return

        risk_exit = protective_exit_triggered(
            is_long=position.is_long,
            entry_price=float(position.avg_px_open),
            current_close=close,
            bar_high=bar.high.as_double(),
            bar_low=bar.low.as_double(),
            profit_target_enabled=self.config.profit_target_enabled,
            profit_target_pct=float(self.config.profit_target_pct),
            stop_loss_enabled=self.config.stop_loss_enabled,
            stop_loss_pct=float(self.config.stop_loss_pct),
        )
        opposite_entry = (
            position.is_long and signals.enter_short
        ) or (
            position.is_short and signals.enter_long
        )
        average_exit = (
            position.is_long and signals.exit_long
        ) or (
            position.is_short and signals.exit_short
        )
        if risk_exit:
            self._latch_exit(True)
        elif opposite_entry:
            # Close the opposite position first; open only once actually flat.
            side = OrderSide.SELL if position.is_long else OrderSide.BUY
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif average_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _append_values(self, bar: Bar) -> None:
        """Append the configured Pine source and close, retaining required history."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        sources = {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + close + close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        source = sources.get(self.config.source)
        if source is None:
            self.log.error(f"Unsupported source: {self.config.source}")
            self.stop()
            return
        self._source_values.append(source)
        self._close_values.append(close)
        maximum = max(
            int(self.config.lookback),
            int(self.config.exit_length),
            int(self.config.trend_length),
        )
        if len(self._source_values) > maximum:
            del self._source_values[:-maximum]
        if len(self._close_values) > maximum:
            del self._close_values[:-maximum]

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit a managed-size market entry; only called when flat."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._source_values.clear()
        self._close_values.clear()
        self._exit_pending = False
        self._deferred_entry = None
