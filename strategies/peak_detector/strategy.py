from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PriceSource = Literal["close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"]


def regression_band(values: list[float], deviation: float) -> tuple[float, float]:
    """Return the current lower and upper Pine linear-regression deviation bands."""
    count = len(values)
    if count == 0:
        raise ValueError("Regression requires at least one value")
    if count == 1:
        fitted = values[0]
        standard_deviation = 0.0
    else:
        x_mean = (count - 1) / 2.0
        y_mean = sum(values) / count
        denominator = sum((index - x_mean) ** 2 for index in range(count))
        slope = sum(
            (index - x_mean) * (value - y_mean)
            for index, value in enumerate(values)
        ) / denominator
        intercept = y_mean - slope * x_mean
        fitted = intercept + slope * (count - 1)
        squared_error = sum(
            (value - (intercept + slope * index)) ** 2
            for index, value in enumerate(values)
        )
        standard_deviation = sqrt(squared_error / count)
    return fitted - standard_deviation * deviation, fitted + standard_deviation * deviation


def peak_signals(
    previous_low: float,
    low: float,
    previous_high: float,
    high: float,
    previous_lower_trigger: float,
    lower_trigger: float,
    previous_upper_trigger: float,
    upper_trigger: float,
) -> tuple[bool, bool]:
    """Return the source long and short cross signals, with long taking priority."""
    long_signal = previous_low >= previous_lower_trigger and low < lower_trigger
    short_signal = previous_high <= previous_upper_trigger and high > upper_trigger
    return long_signal, short_signal and not long_signal


def price_source_value(bar: Bar, source: PriceSource) -> float:
    """Return one Pine-compatible OHLC source value for a bar."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    if source == "open":
        return open_price
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + close * 2.0) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    return close


STRATEGY_SLUG = "peak-detector"


class PeakDetectorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ strategy 366404."""

    instrument_id: InstrumentId
    bar_type: BarType
    price_source: PriceSource = "close"
    length: PositiveInt = 100
    deviation: PositiveFloat = 2.0
    low_threshold_pct: PositiveFloat = 5.0
    high_threshold_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 26
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734


class PeakDetector(Strategy):
    """Trade lower-band crossunders long and upper-band crossovers short.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed 1-unit
    quantity, exposure gate, percent stop from the actual average entry with an exit
    latch, and reduce-only reversals that open only once flat.
    """

    def __init__(self, config: PeakDetectorConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.values: deque[float] = deque(maxlen=int(config.length))
        self.previous_low: float | None = None
        self.previous_high: float | None = None
        self.previous_lower_trigger: float | None = None
        self.previous_upper_trigger: float | None = None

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
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        signal = self._update_signal_state(bar)
        if self._risk_exit(bar):
            return
        if signal is None or self._has_pending():
            return
        long_signal, short_signal = signal
        close = bar.close.as_double()
        # Pine strategy.entry reversal: close reduce-only first, open once flat.
        if long_signal:
            self._reverse_to(OrderSide.BUY, close)
        elif short_signal:
            self._reverse_to(OrderSide.SELL, close)

    def _update_signal_state(self, bar: Bar) -> tuple[bool, bool] | None:
        """Update regression and crossing state, then return long and short signals."""
        self.values.append(price_source_value(bar, self.config.price_source))
        if len(self.values) < self.values.maxlen:
            return None
        lower_band, upper_band = regression_band(list(self.values), float(self.config.deviation))
        lower_trigger = lower_band * (1.0 - float(self.config.low_threshold_pct) / 100.0)
        upper_trigger = upper_band * (1.0 + float(self.config.high_threshold_pct) / 100.0)
        low = bar.low.as_double()
        high = bar.high.as_double()
        signal = None
        if (
            self.previous_low is not None
            and self.previous_high is not None
            and self.previous_lower_trigger is not None
            and self.previous_upper_trigger is not None
        ):
            signal = peak_signals(
                self.previous_low,
                low,
                self.previous_high,
                high,
                self.previous_lower_trigger,
                lower_trigger,
                self.previous_upper_trigger,
                upper_trigger,
            )
        self.previous_low = low
        self.previous_high = high
        self.previous_lower_trigger = lower_trigger
        self.previous_upper_trigger = upper_trigger
        return signal

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.values.clear()
        self.previous_low = None
        self.previous_high = None
        self.previous_lower_trigger = None
        self.previous_upper_trigger = None
