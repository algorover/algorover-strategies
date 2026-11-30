from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal[-1, 0, 1]


class PineEma:
    """Calculate an EMA initialized from the first source value like Pine."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
            return
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value

    def reset(self) -> None:
        self.value = None


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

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


@dataclass(frozen=True)
class ChannelState:
    """Return the current close and asymmetric ATR channel boundaries."""

    price: float
    upper: float
    lower: float


@dataclass(frozen=True)
class CrossSignals:
    """Return the two crossunder events evaluated by the source strategy."""

    enter_long: bool
    enter_short: bool


def evaluate_crosses(previous: ChannelState | None, current: ChannelState) -> CrossSignals:
    """Evaluate Pine crossunder conditions using prior and current series values."""
    if previous is None:
        return CrossSignals(enter_long=False, enter_short=False)
    return CrossSignals(
        enter_long=current.price < current.lower and previous.price >= previous.lower,
        enter_short=current.upper < current.price and previous.upper >= previous.price,
    )


def next_position_side(current: PositionSide, signals: CrossSignals) -> PositionSide:
    """Map each opposite channel cross to the source entry and close sequence."""
    if signals.enter_long:
        return 1
    if signals.enter_short:
        return -1
    return current


class AtrTrailingStopConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 427925."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 26
    upper_multiplier: PositiveFloat = 1.0
    lower_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AtrTrailingStopStrategy(Strategy):
    """Trade five-minute asymmetric EMA/ATR channel crosses from FMZ 427925."""

    def __init__(self, config: AtrTrailingStopConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.ema = PineEma(config.length)
        self.atr = WilderAtr(config.length)
        self._previous_channel: ChannelState | None = None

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
        self.ema.update(close)
        self.atr.update(bar.high.as_double(), bar.low.as_double(), close)
        if self.ema.value is None or self.atr.value is None:
            return

        current_channel = ChannelState(
            price=close,
            upper=self.ema.value + self.atr.value * float(self.config.upper_multiplier),
            lower=self.ema.value - self.atr.value * float(self.config.lower_multiplier),
        )
        signals = evaluate_crosses(self._previous_channel, current_channel)
        self._previous_channel = current_channel
        if not allow_orders:
            return

        current_side = self._current_side()
        target_side = next_position_side(current_side, signals)
        if target_side == current_side:
            return

        raw_quantity = self._target_quantity(close)
        if raw_quantity <= 0.0:
            return
        # Netting reversal keeps the source's one-order behavior. The shared
        # sizing decision already counted the existing gross exposure; this
        # adds only the close quantity required by the venue's netting order.
        if current_side != 0:
            raw_quantity += self._open_quantity()
        self._submit_market_order(target_side, raw_quantity)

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

    def _target_quantity(self, close: float) -> float:
        """Return managed quantity while accounting for current exposure."""
        assert self.instrument is not None
        current_equity, current_gross, reserved = sizing_snapshot(self, close)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
            emit_order_sizing_approved(
                strategy_slug="atr-trailing-stop-strategy",
                instrument_id=str(self.config.instrument_id),
                context={
                    "initial_capital": decision.initial_capital,
                    "leverage": decision.leverage,
                    "order_fraction": decision.order_fraction,
                    "target_notional": decision.target_notional,
                    "quantity": quantity.as_double(),
                    "actual_notional": minimums.actual_notional,
                },
            )
            return quantity.as_double()
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-trailing-stop-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return 0.0

    def _submit_market_order(self, target: PositionSide, raw_quantity: float) -> None:
        """Submit a source-compatible entry or netting reversal market order."""
        assert self.instrument is not None
        if raw_quantity <= 0.0:
            return
        try:
            quantity = round_order_quantity(
                raw_quantity=raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-trailing-stop-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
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
        self.ema.reset()
        self.atr.reset()
        self._previous_channel = None
