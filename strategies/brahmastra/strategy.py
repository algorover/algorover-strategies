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
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    OrderSizingErrorCode,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WeightedMovingAverage:
    """Calculate a Pine-compatible linearly weighted moving average."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("The WMA period must be positive")
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            self.value = None
            return None
        denominator = self.period * (self.period + 1) / 2
        self.value = sum(
            item * weight for weight, item in enumerate(self._values, start=1)
        ) / denominator
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _HullMovingAverage:
    """Calculate the source HMA from its two inner WMAs and final WMA."""

    def __init__(self, period: int) -> None:
        self._half = _WeightedMovingAverage(period // 2)
        self._full = _WeightedMovingAverage(period)
        self._outer = _WeightedMovingAverage(round(sqrt(period)))

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._outer.update(2.0 * half - full)

    def reset(self) -> None:
        self._half.reset()
        self._full.reset()
        self._outer.reset()


class _HullMovingAverage3:
    """Calculate the three-WMA HMA variant used by the source script."""

    def __init__(self, length: int) -> None:
        # Pine coerces these integer-derived WMA lengths to whole bar counts.
        period = length // 2
        self._short = _WeightedMovingAverage(max(1, period // 3))
        self._medium = _WeightedMovingAverage(max(1, period // 2))
        self._long = _WeightedMovingAverage(period)
        self._outer = _WeightedMovingAverage(period)

    def update(self, close: float) -> float | None:
        short = self._short.update(close)
        medium = self._medium.update(close)
        long = self._long.update(close)
        if short is None or medium is None or long is None:
            return None
        return self._outer.update(3.0 * short - medium - long)

    def reset(self) -> None:
        self._short.reset()
        self._medium.reset()
        self._long.reset()
        self._outer.reset()


class _KahlmanFilter:
    """Preserve the recursive filter state from one Pine function call site."""

    def __init__(self, gain: float) -> None:
        self.gain = gain
        self._value: float | None = None
        self._velocity = 0.0

    def update(self, value: float) -> float:
        previous = value if self._value is None else self._value
        delta = value - previous
        smooth = previous + delta * sqrt(self.gain * 2.0)
        self._velocity += self.gain * delta
        self._value = smooth + self._velocity
        return self._value

    def reset(self) -> None:
        self._value = None
        self._velocity = 0.0


class BrahmastraSignal:
    """Maintain both source curves and return a direction only on strict crosses."""

    def __init__(self, length: int, gain: float, use_kahlman: bool = True) -> None:
        self._hma = _HullMovingAverage(length)
        self._hma3 = _HullMovingAverage3(length)
        self._filter_a = _KahlmanFilter(gain)
        self._filter_b = _KahlmanFilter(gain)
        self._use_kahlman = use_kahlman
        self.a: float | None = None
        self.b: float | None = None

    def update(self, price: float, close: float) -> str | None:
        """Update one closed bar and return LONG, SHORT, or no signal."""
        raw_a = self._hma.update(price)
        raw_b = self._hma3.update(close)
        if raw_a is None or raw_b is None:
            return None

        next_a = self._filter_a.update(raw_a) if self._use_kahlman else raw_a
        next_b = self._filter_b.update(raw_b) if self._use_kahlman else raw_b
        previous_a, previous_b = self.a, self.b
        self.a, self.b = next_a, next_b
        if previous_a is None or previous_b is None:
            return None
        if next_b > next_a and previous_b < previous_a:
            return "LONG"
        if next_a > next_b and previous_a < previous_b:
            return "SHORT"
        return None

    def reset(self) -> None:
        self._hma.reset()
        self._hma3.reset()
        self._filter_a.reset()
        self._filter_b.reset()
        self.a = None
        self.b = None


class BrahmastraConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the BRAHMASTRA HMA and Kahlman cross strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 22
    gain: PositiveFloat = 0.7
    use_kahlman: bool = True
    price_source: str = "hl2"
    pivot_lookback: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 4


class Brahmastra(Strategy):
    """Trade strict curve crosses from FMZ strategy 362870 on closed bars."""

    def __init__(self, config: BrahmastraConfig) -> None:
        super().__init__(config)
        if config.length < 2:
            raise ValueError("The lookback length must be at least 2")
        if config.gain < 0.0001:
            raise ValueError("The gain must be at least 0.0001")
        if config.price_source not in {
            "hl2", "high", "low", "open", "close", "hlc3", "hlcc4", "ohlc4"
        }:
            raise ValueError("Unsupported price source")

        self.instrument: Instrument | None = None
        self.signal = BrahmastraSignal(config.length, config.gain, config.use_kahlman)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        direction = self._update_signal(bar)
        if self._loss_exit_hit(
            bar.close.as_double(),
            is_long=self.portfolio.is_net_long(self.config.instrument_id),
            is_short=self.portfolio.is_net_short(self.config.instrument_id),
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if direction is None or self._has_pending_orders():
            return
        close = bar.close.as_double()
        if direction == "LONG":
            self._set_direction(OrderSide.BUY, close)
        else:
            self._set_direction(OrderSide.SELL, close)

    def _update_signal(self, bar: Bar) -> str | None:
        return self.signal.update(self._source_price(bar), bar.close.as_double())

    def _source_price(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        sources = {
            "hl2": (high + low) / 2.0,
            "high": high,
            "low": low,
            "open": open_price,
            "close": close,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + 2.0 * close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        return sources[self.config.price_source]

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _set_direction(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        if side == OrderSide.BUY and self.portfolio.is_net_long(self.config.instrument_id):
            return
        if side == OrderSide.SELL and self.portfolio.is_net_short(self.config.instrument_id):
            return

        # A Pine strategy.entry reversal includes open exposure in one netting order.
        current = abs(float(self.portfolio.net_position(self.config.instrument_id)))
        quantity = self._qty(price, close_quantity=current)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, *, close_quantity: float = 0.0):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            submitted_notional = decision.target_notional + max(close_quantity, 0.0) * price * multiplier
            if gross + reserved + submitted_notional > decision.maximum_notional:
                raise OrderSizingError(
                    OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,
                    "netting reversal exceeds the managed exposure cap",
                    context={
                        "current_gross_exposure": gross,
                        "reserved_open_order_exposure": reserved,
                        "submitted_notional": submitted_notional,
                        "maximum_notional": decision.maximum_notional,
                    },
                )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity + max(close_quantity, 0.0),
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="brahmastra",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="brahmastra",
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": equity,
                "current_gross_exposure": gross,
                "reserved_open_order_exposure": reserved,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _loss_exit_hit(self, price: float, *, is_long: bool, is_short: bool) -> bool:
        entry_price = self._average_entry_price()
        if entry_price is None:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (
            is_long
            and price <= entry_price * (1.0 - stop_fraction)
        ) or (
            is_short
            and price >= entry_price * (1.0 + stop_fraction)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
