from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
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


STRATEGY_SLUG = "momentum-trend-dual-strategy"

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
    rsi_oversold: float,
    rsi_overbought: float,
) -> PositionSide:
    """Return the source direction when both required crosses occur together."""
    price_crossed_lower = close > lower and previous_close <= previous_lower
    rsi_crossed_up = rsi > rsi_oversold and previous_rsi <= rsi_oversold
    if price_crossed_lower and rsi_crossed_up:
        return 1

    price_crossed_upper = close < upper and previous_close >= previous_upper
    rsi_crossed_down = rsi < rsi_overbought and previous_rsi >= rsi_overbought
    if price_crossed_upper and rsi_crossed_down:
        return -1
    return 0


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class MomentumTrendDualStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 439640."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 16
    rsi_value_range: PositiveFloat = 45.0
    bb_length: PositiveInt = 20
    standard_deviations: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.002233


class MomentumTrendDualStrategy(Strategy):
    """Trade simultaneous RSI and Bollinger crosses and reverse on opposition.

    Pine submits each stop entry beyond an already completed crossover, making
    the stop marketable immediately. A market order from the completed bar event
    preserves that next-available-fill behavior without leaving a resting stop.
    The source has no independent stop-loss or take-profit behavior.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the fixed one-unit quantity. An opposite signal
    closes reduce-only first and opens only after ``on_position_closed`` proves
    the account flat with nothing pending, instead of one double-size netting
    order. An added ``stop_loss_pct`` stop from the actual average entry (or a
    position without an average entry) cancels open orders and latches
    reduce-only closes until flat.
    """

    def __init__(self, config: MomentumTrendDualStrategyConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.bollinger = SourceBollingerBands(config.bb_length, config.standard_deviations)
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._previous_close: float | None = None
        self._previous_lower: float | None = None
        self._previous_upper: float | None = None
        self._previous_rsi: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[PositionSide, float] | None = None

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
        side: PositionSide = 0
        exit_now = False
        if allow_orders:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None
            side = self._current_side()
            if side != 0:
                average_entry = self._average_entry()
                exit_now = average_entry is None or stop_loss_hit(
                    side,
                    bar.low.as_double(),
                    bar.high.as_double(),
                    average_entry,
                    float(self.config.stop_loss_pct),
                )

        self.bollinger.update(close)
        self.rsi.update_raw(close)
        direction: PositionSide = 0
        if self.bollinger.initialized and self.rsi.initialized:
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
                direction = entry_direction(
                    previous_close=self._previous_close,
                    close=close,
                    previous_lower=self._previous_lower,
                    lower=self.bollinger.lower,
                    previous_upper=self._previous_upper,
                    upper=self.bollinger.upper,
                    previous_rsi=self._previous_rsi,
                    rsi=rsi,
                    rsi_oversold=float(self.config.rsi_value_range),
                    rsi_overbought=100.0 - float(self.config.rsi_value_range),
                )

            # Store completed values so Pine crossover compares against prior series.
            self._previous_close = close
            self._previous_lower = self.bollinger.lower
            self._previous_upper = self.bollinger.upper
            self._previous_rsi = rsi

        if not allow_orders:
            return
        if exit_now or self._exit_pending:
            if self._latch_exit(side != 0) or exit_now:
                return
            side = 0
        self._submit_market_target(direction, side, close)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_market_target(self, target: PositionSide, current_side: PositionSide, price: float) -> None:
        """Open or reverse one source position without same-side pyramiding."""
        if target == 0 or target == current_side:
            return
        if current_side != 0:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending_orders():
            return
        self._submit_entry(target, price)

    def _submit_entry(self, target: PositionSide, price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
        self.bollinger.reset()
        self.rsi.reset()
        self._previous_close = None
        self._previous_lower = None
        self._previous_upper = None
        self._previous_rsi = None
        self._exit_pending = False
        self._deferred_entry = None
