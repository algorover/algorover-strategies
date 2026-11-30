from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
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


PositionDirection = Literal[-1, 0, 1]


class PineBollingerBands:
    """Calculate Pine v2 SMA bands with population standard deviation."""

    def __init__(self, length: int, multiplier: float) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.length = length
        self.multiplier = multiplier
        self._values: deque[float] = deque(maxlen=length)
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return self.upper is not None

    def update(self, value: float) -> None:
        self._values.append(value)
        if len(self._values) < self.length:
            return
        basis = sum(self._values) / self.length
        deviation = sqrt(sum((item - basis) ** 2 for item in self._values) / self.length)
        offset = self.multiplier * deviation
        self.upper = basis + offset
        self.lower = basis - offset

    def reset(self) -> None:
        self._values.clear()
        self.upper = None
        self.lower = None


def signal_direction(
    *,
    previous_close: float,
    close: float,
    previous_lower: float,
    lower: float,
    previous_upper: float,
    upper: float,
    previous_rsi: float,
    rsi: float,
    rsi_threshold: float,
) -> PositionDirection:
    """Return the entry direction when both Pine crosses occur on one bar."""
    if close > lower and previous_close <= previous_lower:
        if rsi > rsi_threshold and previous_rsi <= rsi_threshold:
            return 1
    if close < upper and previous_close >= previous_upper:
        if rsi < rsi_threshold and previous_rsi >= rsi_threshold:
            return -1
    return 0


class BollingerBandRsiDualLineStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configure the one-hour FMZ Bollinger and RSI strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 6
    bb_length: PositiveInt = 200
    bb_multiplier: PositiveFloat = 2.0
    rsi_threshold: float = 50.0
    trade_size: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 13
    trade_start_ns: PositiveInt = 1


class BollingerBandRsiDualLineStrategy(Strategy):
    """Reverse positions on simultaneous RSI and Bollinger close crosses.

    The Pine entries use stops that are already marketable after each confirmed
    close crossover. Submitting a market order from the completed bar preserves
    their next-available-fill behavior. The source has no protective stop-loss
    or take-profit exit.
    """

    def __init__(self, config: BollingerBandRsiDualLineStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = PineBollingerBands(config.bb_length, config.bb_multiplier)
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._previous_close: float | None = None
        self._previous_lower: float | None = None
        self._previous_upper: float | None = None
        self._previous_rsi: float | None = None
        self._bars_in_position = 0
        self._pending_direction: PositionDirection = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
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
        self.bollinger.update(close)
        self.rsi.update_raw(close)
        if not self.bollinger.initialized or not self.rsi.initialized:
            return

        assert self.bollinger.lower is not None
        assert self.bollinger.upper is not None
        rsi = self.rsi.value * 100.0
        previous_values = self._previous_values()
        if allow_orders and previous_values is not None:
            current = self._current_direction()
            if current != 0:
                self._bars_in_position += 1
                positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                if positions:
                    entry = float(positions[0].avg_px_open)
                    stopped = (current > 0 and close <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)) or (
                        current < 0 and close >= entry * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                    )
                    if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                        self.close_all_positions(self.config.instrument_id, reduce_only=True)
                        self._bars_in_position = 0
                        self._pending_direction = 0
                        return
            previous_close, previous_lower, previous_upper, previous_rsi = previous_values
            direction = signal_direction(
                previous_close=previous_close,
                close=close,
                previous_lower=previous_lower,
                lower=self.bollinger.lower,
                previous_upper=previous_upper,
                upper=self.bollinger.upper,
                previous_rsi=previous_rsi,
                rsi=rsi,
                rsi_threshold=self.config.rsi_threshold,
            )
            self._submit_target(direction, close)

        # Retain completed series values for Pine crossover comparisons.
        self._previous_close = close
        self._previous_lower = self.bollinger.lower
        self._previous_upper = self.bollinger.upper
        self._previous_rsi = rsi

    def _previous_values(self) -> tuple[float, float, float, float] | None:
        """Return prior close, lower band, upper band, and RSI when ready."""
        values = (
            self._previous_close,
            self._previous_lower,
            self._previous_upper,
            self._previous_rsi,
        )
        if any(value is None for value in values):
            return None
        return values  # type: ignore[return-value]

    def _current_direction(self) -> PositionDirection:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target(self, target: PositionDirection, price: float) -> None:
        """Open or reverse one position while preserving source pyramiding zero."""
        current = self._current_direction()
        if target == 0 and current == 0 and self._pending_direction != 0:
            target = self._pending_direction
        if target == 0 or target == current:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if current != 0:
            self._pending_direction = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        self._pending_direction = 0
        self._bars_in_position = 0

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw:self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-band-rsi-dual-line-strategy", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-band-rsi-dual-line-strategy", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                     "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                     "actual_notional":minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.rsi.reset()
        self._previous_close = None
        self._previous_lower = None
        self._previous_upper = None
        self._previous_rsi = None
        self._bars_in_position = 0
        self._pending_direction = 0
