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
class CrossSignals:
    """Return the close-versus-stop crossover events for one completed bar."""

    buy: bool
    sell: bool


def calculate_trailing_stop(
    previous_stop: float | None,
    previous_close: float,
    close: float,
    atr: float,
    multiplier: float,
) -> float:
    """Return the recursive ATR stop using the Pine branch ordering."""
    prior_stop = previous_stop if previous_stop is not None else 0.0
    loss = multiplier * atr
    if close > prior_stop and previous_close > prior_stop:
        return max(prior_stop, close - loss)
    if close < prior_stop and previous_close < prior_stop:
        return min(prior_stop, close + loss)
    if close > prior_stop:
        return close - loss
    return close + loss


def evaluate_crosses(
    previous_close: float,
    previous_stop: float | None,
    close: float,
    stop: float,
) -> CrossSignals:
    """Evaluate strict Pine crossover and crossunder conditions."""
    if previous_stop is None:
        return CrossSignals(buy=False, sell=False)
    return CrossSignals(
        buy=close > stop and previous_close <= previous_stop,
        sell=close < stop and previous_close >= previous_stop,
    )


def next_position_side(
    current: PositionSide,
    signals: CrossSignals,
    use_shorts: bool,
) -> PositionSide:
    """Map source entries and closes to a net target position side."""
    if signals.buy:
        return 1
    if signals.sell:
        return -1 if use_shorts else 0
    return current


class AtrTrailingStopsConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the representable defaults from FMZ 428813."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 5
    atr_multiplier: PositiveFloat = 3.5
    use_shorts: bool = False
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AtrTrailingStopsStrategy(Strategy):
    """Trade hourly close crosses of the recursive ATR trailing stop."""

    def __init__(self, config: AtrTrailingStopsConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.atr = WilderAtr(config.atr_period)
        self._previous_close: float | None = None
        self._trailing_stop: float | None = None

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
        self.atr.update(bar.high.as_double(), bar.low.as_double(), close)
        if self.atr.value is None or self._previous_close is None:
            self._previous_close = close
            return

        previous_stop = self._trailing_stop
        stop = calculate_trailing_stop(
            previous_stop,
            self._previous_close,
            close,
            self.atr.value,
            float(self.config.atr_multiplier),
        )
        signals = evaluate_crosses(self._previous_close, previous_stop, close, stop)
        self._previous_close = close
        self._trailing_stop = stop
        if not allow_orders:
            return

        current_side = self._current_side()
        target_side = next_position_side(current_side, signals, self.config.use_shorts)
        if target_side == current_side:
            return
        if target_side == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        raw_quantity = self._target_quantity(close)
        if raw_quantity <= 0.0:
            return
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
                strategy_slug="atr-trailing-stops-strategy",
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
                strategy_slug="atr-trailing-stops-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return 0.0

    def _submit_market_order(self, target: PositionSide, raw_quantity: float) -> None:
        """Submit an entry or a netting reversal market order."""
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
                strategy_slug="atr-trailing-stops-strategy",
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
        self.atr.reset()
        self._previous_close = None
        self._trailing_stop = None
