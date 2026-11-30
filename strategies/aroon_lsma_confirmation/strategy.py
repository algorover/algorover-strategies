from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _linreg_endpoint(values: deque[float], length: int) -> float | None:
    """Return the zero-offset linear regression value at the latest sample."""
    if len(values) < length:
        return None
    series = list(values)[-length:]
    count = len(series)
    sum_x = sum(range(count))
    sum_y = sum(series)
    sum_xy = sum(index * value for index, value in enumerate(series))
    sum_x2 = sum(index * index for index in range(count))
    denominator = count * sum_x2 - sum_x * sum_x
    if denominator == 0:
        return series[-1]
    slope = (count * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / count
    return intercept + slope * (count - 1)


def _periods_since_most_recent_extreme(values: deque[float], *, highest: bool) -> int:
    """Match Pine's most-recent tie handling for highestbars and lowestbars."""
    extreme = max(values) if highest else min(values)
    for offset, value in enumerate(reversed(values)):
        if value == extreme:
            return offset
    raise RuntimeError("Extreme value was not found")


def _aroon_values(
    highs: deque[float],
    lows: deque[float],
    length: int,
) -> tuple[float, float] | None:
    """Calculate the source's Aroon pair over its length-plus-one window."""
    if len(highs) < length + 1 or len(lows) < length + 1:
        return None
    high_offset = _periods_since_most_recent_extreme(highs, highest=True)
    low_offset = _periods_since_most_recent_extreme(lows, highest=False)
    upper = 100.0 * (length - high_offset) / length
    lower = 100.0 * (length - low_offset) / length
    return upper, lower


def _cross_signals(
    *,
    previous_upper: float | None,
    previous_lower: float | None,
    upper: float,
    lower: float,
    close: float,
    lsma: float,
) -> tuple[bool, bool]:
    """Return the long-entry and long-exit signals in source order."""
    if previous_upper is None or previous_lower is None:
        return False, False
    cross_up = previous_upper <= previous_lower and upper > lower
    cross_down = previous_upper >= previous_lower and upper < lower
    return cross_up and close > lsma, cross_down and close < lsma


class AroonLsmaConfirmationConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    aroon_length: PositiveInt = 15
    lsma_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 90
    warmup_days: PositiveInt = 30


class AroonLsmaConfirmation(Strategy):
    """Long-only Aroon crossover strategy confirmed by a zero-offset LSMA.

    The source enters on an Aroon upper crossover while close is above LSMA and
    closes the long on the mirrored crossunder while close is below LSMA. It
    defines no stop-loss or take-profit orders and evaluates one-day bars.
    """

    def __init__(self, config: AroonLsmaConfirmationConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.aroon_length) + 1)
        self._lows: deque[float] = deque(maxlen=int(config.aroon_length) + 1)
        self._closes: deque[float] = deque(maxlen=int(config.lsma_length))
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._entry_price = 0.0
        self._hold_bars = 0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        enter_long, exit_long = self._advance(bar)
        if self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=False):
            return
        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_risk_state()
        elif enter_long and not is_long:
            self._enter_long(close)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(bar.close.as_double())
        aroon = _aroon_values(self._highs, self._lows, int(self.config.aroon_length))
        lsma = _linreg_endpoint(self._closes, int(self.config.lsma_length))
        if aroon is None:
            return False, False

        upper, lower = aroon
        signals = (False, False)
        if lsma is not None:
            signals = _cross_signals(
                previous_upper=self._previous_upper,
                previous_lower=self._previous_lower,
                upper=upper,
                lower=lower,
                close=bar.close.as_double(),
                lsma=lsma,
            )
        self._previous_upper = upper
        self._previous_lower = lower
        return signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            self._clear_risk_state()
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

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
        self._mark_entry(price)

    def _quantity(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="aroon-lsma-confirmation", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="aroon-lsma-confirmation", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._previous_upper = None
        self._previous_lower = None
        self._clear_risk_state()
