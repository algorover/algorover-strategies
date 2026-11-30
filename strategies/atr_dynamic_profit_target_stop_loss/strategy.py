from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal[-1, 0, 1]


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class VolatilityStop:
    """Maintain the source's recursive ATR stop and trend state on closed bars."""

    def __init__(self, length: int, multiplier: float) -> None:
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.multiplier = multiplier
        self.atr = WilderAtr(length)
        self.value: float | None = None
        self.is_uptrend: bool | None = None
        self._maximum: float | None = None
        self._minimum: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, *, high: float, low: float, close: float) -> None:
        """Update state and expose the current stop through ``value``."""
        maximum = max(self._maximum if self._maximum is not None else 0.0, close)
        minimum = min(self._minimum if self._minimum is not None else 0.0, close)
        self.atr.update(high, low, close)
        if self.atr.value is None:
            self._maximum = maximum
            self._minimum = minimum
            self.is_uptrend = None
            return

        previous_uptrend = self.is_uptrend if self.is_uptrend is not None else True
        raw_stop = (
            maximum - self.multiplier * self.atr.value
            if previous_uptrend
            else minimum + self.multiplier * self.atr.value
        )
        previous_stop = self.value if self.value is not None else 0.0
        candidate = max(previous_stop, raw_stop) if previous_uptrend else min(previous_stop, raw_stop)
        is_uptrend = close - candidate >= 0.0
        trend_changed = is_uptrend != previous_uptrend

        self._maximum = close if trend_changed else maximum
        self._minimum = close if trend_changed else minimum
        if trend_changed:
            self.value = (
                self._maximum - self.multiplier * self.atr.value
                if is_uptrend
                else self._minimum + self.multiplier * self.atr.value
            )
        else:
            self.value = candidate
        self.is_uptrend = is_uptrend

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self.is_uptrend = None
        self._maximum = None
        self._minimum = None


def target_side(close: float, stop: float | None) -> PositionSide:
    """Return 1 above the stop, -1 below it, or 0 at equality or during warm-up."""
    if stop is None:
        return 0
    if close > stop:
        return 1
    if close < stop:
        return -1
    return 0


def target_order_quantity(
    *,
    current_side: PositionSide,
    target: PositionSide,
    configured_quantity: float,
    open_quantity: float,
) -> float:
    """Return entry size, including the open position when reversing direction."""
    if target == 0 or target == current_side:
        return 0.0
    if current_side != 0:
        return configured_quantity + open_quantity
    return configured_quantity


class AtrDynamicProfitTargetStopLossConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 426801."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1


class AtrDynamicProfitTargetStopLossStrategy(Strategy):
    """Trade the source's daily ATR volatility-stop direction and reversals."""

    def __init__(self, config: AtrDynamicProfitTargetStopLossConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.volatility_stop = VolatilityStop(config.length, config.multiplier)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        self.volatility_stop.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        if not allow_orders:
            return
        target = target_side(close, self.volatility_stop.value)
        current_side = self._current_side()
        if target != 0 and target != current_side:
            self._submit_market_order(target, close, 2.0 if current_side else 1.0)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_market_order(self, target: PositionSide, price: float, size_multiplier: float) -> None:
        """Submit a market entry or a single market reversal order."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=size_multiplier, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except (OrderSizingError, ValueError) as exc:
            if isinstance(exc, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug="atr-dynamic-profit-target-stop-loss", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="atr-dynamic-profit-target-stop-loss", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double()})
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.volatility_stop.reset()
