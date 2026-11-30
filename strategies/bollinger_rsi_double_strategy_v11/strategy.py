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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal[-1, 0, 1]


class SourceBollingerBands:
    """Calculate Pine v2 SMA bands with population standard deviation."""

    def __init__(self, length: int, standard_deviations: float) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if standard_deviations <= 0.0:
            raise ValueError("standard_deviations must be positive")
        self.length = length
        self.standard_deviations = standard_deviations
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
        offset = self.standard_deviations * deviation
        self.upper = basis + offset
        self.lower = basis - offset

    def reset(self) -> None:
        self._values.clear()
        self.upper = None
        self.lower = None


def entry_direction(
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
) -> PositionSide:
    """Return the source direction when both required crosses occur together."""
    price_crossed_lower = close > lower and previous_close <= previous_lower
    rsi_crossed_up = rsi > rsi_threshold and previous_rsi <= rsi_threshold
    if price_crossed_lower and rsi_crossed_up:
        return 1

    price_crossed_upper = close < upper and previous_close >= previous_upper
    rsi_crossed_down = rsi < rsi_threshold and previous_rsi >= rsi_threshold
    if price_crossed_upper and rsi_crossed_down:
        return -1
    return 0


class BollingerRsiDoubleStrategyV11Config(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 361661."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 6
    bb_length: PositiveInt = 200
    standard_deviations: PositiveFloat = 2.0
    rsi_threshold: float = 50.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1


class BollingerRsiDoubleStrategyV11Strategy(Strategy):
    """Trade completed-bar double crosses and reverse on opposite signals.

    Pine submits each stop entry beyond an already completed crossover, so the
    stop is marketable immediately. A market order submitted from the bar event
    preserves that next-available-fill behavior without creating a resting stop.
    The source defines no protective stop-loss or take-profit order.
    """

    def __init__(self, config: BollingerRsiDoubleStrategyV11Config) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = SourceBollingerBands(config.bb_length, config.standard_deviations)
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._previous_close: float | None = None
        self._previous_lower: float | None = None
        self._previous_upper: float | None = None
        self._previous_rsi: float | None = None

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
        self.bollinger.update(close)
        self.rsi.update_raw(close)
        if not self.bollinger.initialized or not self.rsi.initialized:
            return

        assert self.bollinger.lower is not None
        assert self.bollinger.upper is not None
        rsi = self.rsi.value * 100.0
        if (
            allow_orders
            and self._previous_close is not None
            and self._previous_lower is not None
            and self._previous_upper is not None
            and self._previous_rsi is not None
        ):
            if self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ) or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ):
                self._store_completed_values(close, rsi)
                return
            direction = entry_direction(
                previous_close=self._previous_close,
                close=close,
                previous_lower=self._previous_lower,
                lower=self.bollinger.lower,
                previous_upper=self._previous_upper,
                upper=self.bollinger.upper,
                previous_rsi=self._previous_rsi,
                rsi=rsi,
                rsi_threshold=self.config.rsi_threshold,
            )
            if not self._real_loss_exit(close):
                self._submit_market_target(direction, close)

        # Store the completed values so Pine crossover uses the prior bar series.
        self._store_completed_values(close, rsi)

    def _store_completed_values(self, close: float, rsi: float) -> None:
        assert self.bollinger.lower is not None
        assert self.bollinger.upper is not None
        self._previous_close = close
        self._previous_lower = self.bollinger.lower
        self._previous_upper = self.bollinger.upper
        self._previous_rsi = rsi

    def _real_loss_exit(self, close: float) -> bool:
        side = self._current_side()
        entry_price = self._average_entry_price()
        if side == 0 or entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        hit = (
            close <= entry_price * (1.0 - stop_fraction)
            if side > 0
            else close >= entry_price * (1.0 + stop_fraction)
        )
        if hit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return hit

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

    def _submit_market_target(self, target: PositionSide, price: float) -> None:
        """Open or reverse one source position without same-side pyramiding."""
        current_side = self._current_side()
        if target == 0 or target == current_side:
            return
        assert self.instrument is not None
        quantity = self._qty(
            price=price,
            close_quantity=self._open_quantity() if current_side != 0 else 0.0,
        )
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, *, close_quantity: float = 0.0):
        """Size one replacement target and count current gross exposure."""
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
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity + max(float(close_quantity), 0.0),
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bollinger-rsi-double-strategy-v11",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bollinger-rsi-double-strategy-v11",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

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
        self.bollinger.reset()
        self.rsi.reset()
        self._previous_close = None
        self._previous_lower = None
        self._previous_upper = None
        self._previous_rsi = None
