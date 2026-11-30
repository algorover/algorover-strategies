from __future__ import annotations

from datetime import timedelta
from math import exp, floor, sqrt
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SUPPORTED_MA_TYPES = frozenset(
    {"SMA", "EMA", "WMA", "ALMA", "VWMA", "HMA", "LSMA", "SMMA", "DEMA"},
)
SUPPORTED_SOURCES = frozenset(
    {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"},
)


def crossed_over(prev_short: float, prev_long: float, short: float, long: float) -> bool:
    """Return whether the short average crossed strictly above the long average."""
    return prev_short <= prev_long and short > long


def crossed_under(prev_short: float, prev_long: float, short: float, long: float) -> bool:
    """Return whether the short average crossed strictly below the long average."""
    return prev_short >= prev_long and short < long


def _sma(values: Sequence[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def _ema_series(values: Sequence[float], length: int) -> list[float | None]:
    """Return a Pine-compatible EMA series seeded with the first complete SMA."""
    result: list[float | None] = [None] * len(values)
    if len(values) < length:
        return result
    current = sum(values[:length]) / length
    result[length - 1] = current
    alpha = 2.0 / (length + 1.0)
    for index in range(length, len(values)):
        current = alpha * values[index] + (1.0 - alpha) * current
        result[index] = current
    return result


def _wma(values: Sequence[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2
    return sum((index + 1) * value for index, value in enumerate(window)) / denominator


def _alma(values: Sequence[float], length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    center = offset * (length - 1)
    width = length / sigma
    weights = [exp(-((index - center) ** 2) / (2.0 * width * width)) for index in range(length)]
    window = values[-length:]
    return sum(value * weight for value, weight in zip(window, weights)) / sum(weights)


def _vwma(values: Sequence[float], volumes: Sequence[float], length: int) -> float | None:
    if len(values) < length or len(volumes) < length:
        return None
    value_window = values[-length:]
    volume_window = volumes[-length:]
    total_volume = sum(volume_window)
    if total_volume == 0:
        return None
    return sum(value * volume for value, volume in zip(value_window, volume_window)) / total_volume


def _hma(values: Sequence[float], length: int) -> float | None:
    half_length = max(1, length // 2)
    root_length = max(1, floor(sqrt(length) + 0.5))
    differences: list[float] = []
    first_index = length - 1
    for end_index in range(first_index, len(values)):
        prefix = values[: end_index + 1]
        half = _wma(prefix, half_length)
        full = _wma(prefix, length)
        if half is not None and full is not None:
            differences.append(2.0 * half - full)
    return _wma(differences, root_length)


def _lsma(values: Sequence[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denominator = sum((index - x_mean) ** 2 for index in range(length))
    slope = 0.0 if denominator == 0 else sum(
        (index - x_mean) * (value - y_mean) for index, value in enumerate(window)
    ) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


def _smma(values: Sequence[float], length: int) -> float | None:
    if len(values) < length:
        return None
    current = sum(values[:length]) / length
    for value in values[length:]:
        current = (current * (length - 1) + value) / length
    return current


def _dema(values: Sequence[float], length: int) -> float | None:
    first = _ema_series(values, length)
    available = [value for value in first if value is not None]
    second = _ema_series(available, length)
    if not available or not second or second[-1] is None or first[-1] is None:
        return None
    return 2.0 * first[-1] - second[-1]


def moving_average(
    values: Sequence[float],
    volumes: Sequence[float],
    ma_type: str,
    length: int,
    alma_offset: float = 0.85,
    alma_sigma: float = 6.0,
    lsma_offset: int = 0,
) -> float | None:
    """Calculate one of the nine FMZ moving averages from completed bars."""
    if ma_type == "SMA":
        return _sma(values, length)
    if ma_type == "EMA":
        series = _ema_series(values, length)
        return series[-1] if series else None
    if ma_type == "WMA":
        return _wma(values, length)
    if ma_type == "ALMA":
        return _alma(values, length, alma_offset, alma_sigma)
    if ma_type == "VWMA":
        return _vwma(values, volumes, length)
    if ma_type == "HMA":
        return _hma(values, length)
    if ma_type == "LSMA":
        return _lsma(values, length, lsma_offset)
    if ma_type == "SMMA":
        return _smma(values, length)
    if ma_type == "DEMA":
        return _dema(values, length)
    raise ValueError(f"Unsupported moving average type: {ma_type}")


STRATEGY_SLUG = "nine-types-moving-average-crossover"


class NineTypesMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "SMA"
    short_ma_length: PositiveInt = 5
    short_ma_source: str = "close"
    long_ma_length: PositiveInt = 15
    long_ma_source: str = "close"
    alma_offset: float = 0.85
    alma_sigma: PositiveFloat = 6.0
    lsma_offset: int = 0
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: float = 0.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class NineTypesMovingAverageCrossover(Strategy):
    """Nine-type moving-average crossover with close-based protective exits.

    FMZ strategy 437376 uses completed daily bars. Crossovers reverse the active
    position. The optional take-profit level is anchored to the next bar open, which
    matches the source strategy's default market-order timing.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate;
    ``stop_loss_pct`` is now a mandatory percent stop from the actual average entry
    (completed-bar high/low) with an exit latch instead of the optional next-open
    close stop; reversals close reduce-only first and open only when flat.
    """

    def __init__(self, config: NineTypesMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.ma_type not in SUPPORTED_MA_TYPES:
            raise ValueError(f"Unsupported moving average type: {config.ma_type}")
        if config.short_ma_source not in SUPPORTED_SOURCES:
            raise ValueError(f"Unsupported short moving average source: {config.short_ma_source}")
        if config.long_ma_source not in SUPPORTED_SOURCES:
            raise ValueError(f"Unsupported long moving average source: {config.long_ma_source}")
        if not 0.0 <= config.alma_offset <= 1.0:
            raise ValueError("alma_offset must be between 0 and 1")
        if config.take_profit_pct < 0.0:
            raise ValueError("take_profit_pct must be non-negative")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._short_values: list[float] = []
        self._long_values: list[float] = []
        self._volumes: list[float] = []
        self._prev_short_ma: float | None = None
        self._prev_long_ma: float | None = None
        self._active_side = 0
        self._entry_price: float | None = None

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

    def _source_value(self, bar: Bar, source: str) -> float:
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
            return (high + low + 2.0 * close) / 4.0
        if source == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return close

    def _append_bar(self, bar: Bar) -> tuple[float | None, float | None]:
        self._short_values.append(self._source_value(bar, self.config.short_ma_source))
        self._long_values.append(self._source_value(bar, self.config.long_ma_source))
        self._volumes.append(bar.volume.as_double())
        short_ma = moving_average(
            self._short_values,
            self._volumes,
            self.config.ma_type,
            self.config.short_ma_length,
            self.config.alma_offset,
            self.config.alma_sigma,
            self.config.lsma_offset,
        )
        long_ma = moving_average(
            self._long_values,
            self._volumes,
            self.config.ma_type,
            self.config.long_ma_length,
            self.config.alma_offset,
            self.config.alma_sigma,
            self.config.lsma_offset,
        )
        return short_ma, long_ma

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar) or data.bar_type != self.signal_bar_type:
            return
        short_ma, long_ma = self._append_bar(data)
        if short_ma is not None and long_ma is not None:
            self._prev_short_ma = short_ma
            self._prev_long_ma = long_ma

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        self._sync_position(bar.open.as_double())
        short_ma, long_ma = self._append_bar(bar)
        if self._risk_exit(bar):
            if short_ma is not None and long_ma is not None:
                self._prev_short_ma = short_ma
                self._prev_long_ma = long_ma
            return
        if short_ma is None or long_ma is None:
            return
        if self._prev_short_ma is None or self._prev_long_ma is None:
            self._prev_short_ma = short_ma
            self._prev_long_ma = long_ma
            return

        long_signal = crossed_over(self._prev_short_ma, self._prev_long_ma, short_ma, long_ma)
        short_signal = crossed_under(self._prev_short_ma, self._prev_long_ma, short_ma, long_ma)
        close = bar.close.as_double()
        if not self._has_pending():
            if long_signal:
                self._reverse_to(OrderSide.BUY, close)
            elif short_signal:
                self._reverse_to(OrderSide.SELL, close)
            elif self._protective_exit_hit(close):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

        self._prev_short_ma = short_ma
        self._prev_long_ma = long_ma

    def _sync_position(self, next_bar_open: float) -> None:
        side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else (
            -1 if self.portfolio.is_net_short(self.config.instrument_id) else 0
        )
        if side != self._active_side:
            self._active_side = side
            self._entry_price = next_bar_open if side else None

    def _protective_exit_hit(self, close: float) -> bool:
        if self._active_side == 0 or self._entry_price is None:
            return False
        # The loss side is handled by _risk_exit (stop_loss_pct from avg_px_open).
        profit_fraction = self.config.take_profit_pct / 100.0
        if self._active_side > 0:
            return profit_fraction > 0.0 and close >= self._entry_price * (1.0 + profit_fraction)
        return profit_fraction > 0.0 and close <= self._entry_price * (1.0 - profit_fraction)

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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._short_values.clear()
        self._long_values.clear()
        self._volumes.clear()
        self._prev_short_ma = None
        self._prev_long_ma = None
        self._active_side = 0
        self._entry_price = None
