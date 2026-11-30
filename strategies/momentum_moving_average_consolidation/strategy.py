from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-moving-average-consolidation"
MAX_ENTRIES = 2  # Source pyramiding limit: one entry plus one add.


@dataclass(frozen=True)
class IndicatorValues:
    """Return the current and prior values required by the source rules."""

    ema: float
    ema_one_bar_ago: float
    hma: float
    hma_one_bar_ago: float
    hma_two_bars_ago: float
    rsi: float
    rsi_one_bar_ago: float


@dataclass(frozen=True)
class ExitSignals:
    """Return independently evaluated partial and full-close decisions."""

    partial: bool
    stop: bool
    hma_cross: bool


def weighted_moving_average(values: list[float], period: int) -> float | None:
    """Return a Pine-compatible WMA for the final window."""
    if period <= 0 or len(values) < period:
        return None
    window = values[-period:]
    denominator = period * (period + 1) / 2
    return sum(value * weight for weight, value in enumerate(window, 1)) / denominator


def exponential_moving_average(values: list[float], period: int) -> float | None:
    """Return an EMA seeded by the first complete SMA window."""
    if period <= 0 or len(values) < period:
        return None
    ema = sum(values[:period]) / period
    alpha = 2.0 / (period + 1.0)
    for value in values[period:]:
        ema = alpha * value + (1.0 - alpha) * ema
    return ema


def relative_strength_index(values: list[float], period: int) -> float | None:
    """Return Wilder RSI using the same recursive smoothing as Pine RSI."""
    if period <= 0 or len(values) <= period:
        return None
    changes = [current - previous for previous, current in zip(values, values[1:])]
    average_gain = sum(max(change, 0.0) for change in changes[:period]) / period
    average_loss = sum(max(-change, 0.0) for change in changes[:period]) / period
    for change in changes[period:]:
        average_gain = (average_gain * (period - 1) + max(change, 0.0)) / period
        average_loss = (average_loss * (period - 1) + max(-change, 0.0)) / period
    if average_loss == 0.0:
        return 100.0 if average_gain > 0.0 else 0.0
    relative_strength = average_gain / average_loss
    return 100.0 - 100.0 / (1.0 + relative_strength)


def hull_moving_average(values: list[float], period: int) -> float | None:
    """Return the source HMA built from half, full, and square-root WMAs."""
    half_period = period // 2
    hull_period = round(sqrt(period))
    required = period + hull_period - 1
    if half_period <= 0 or len(values) < required:
        return None
    components: list[float] = []
    for end in range(len(values) - hull_period + 1, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_period)
        full = weighted_moving_average(prefix, period)
        assert half is not None and full is not None
        components.append(2.0 * half - full)
    return weighted_moving_average(components, hull_period)


def indicator_values(
    closes: list[float],
    *,
    moving_average_length: int,
    rsi_length: int,
) -> IndicatorValues | None:
    """Return all aligned indicator values once every source input is warm."""
    ema = exponential_moving_average(closes, moving_average_length)
    ema_one_bar_ago = exponential_moving_average(closes[:-1], moving_average_length)
    hma = hull_moving_average(closes, moving_average_length)
    hma_one_bar_ago = hull_moving_average(closes[:-1], moving_average_length)
    hma_two_bars_ago = hull_moving_average(closes[:-2], moving_average_length)
    rsi = relative_strength_index(closes, rsi_length)
    rsi_one_bar_ago = relative_strength_index(closes[:-1], rsi_length)
    if None in (
        ema,
        ema_one_bar_ago,
        hma,
        hma_one_bar_ago,
        hma_two_bars_ago,
        rsi,
        rsi_one_bar_ago,
    ):
        return None
    return IndicatorValues(
        ema=float(ema),
        ema_one_bar_ago=float(ema_one_bar_ago),
        hma=float(hma),
        hma_one_bar_ago=float(hma_one_bar_ago),
        hma_two_bars_ago=float(hma_two_bars_ago),
        rsi=float(rsi),
        rsi_one_bar_ago=float(rsi_one_bar_ago),
    )


def should_enter(position_size: float, values: IndicatorValues) -> bool:
    """Preserve the source entry rule, including its one-unit size gate."""
    return (
        position_size < 1.0
        and values.hma < values.ema
        and values.hma > values.hma_two_bars_ago
        and values.rsi < 70.0
    )


def should_add(
    position_size: float,
    close: float,
    average_entry_price: float,
    values: IndicatorValues,
) -> bool:
    """Return whether the source permits its second pyramided entry."""
    crosses_30 = values.rsi > 30.0 and values.rsi_one_bar_ago <= 30.0
    crosses_40 = values.rsi > 40.0 and values.rsi_one_bar_ago <= 40.0
    return (
        position_size >= 1.0
        and close < average_entry_price
        and (crosses_30 or crosses_40)
    )


def next_stop_price(
    previous_stop: float,
    *,
    position_size: float,
    current_open: float,
    current_close: float,
    previous_close: float,
    average_entry_price: float,
    stop_loss_percent: float,
) -> float:
    """Return the persistent source stop after processing the current bar."""
    if abs(position_size) <= 1.0:
        return 0.0
    if (
        current_close > previous_close
        and current_close > current_open
        and current_close > average_entry_price
    ):
        return previous_close * (1.0 - stop_loss_percent / 100.0)
    return previous_stop


def exit_signals(
    *,
    position_size: float,
    close: float,
    average_entry_price: float,
    stop_price: float,
    values: IndicatorValues,
    take_partial_profits: bool,
) -> ExitSignals:
    """Return the source partial, trailing-stop, and profitable HMA exits."""
    has_position = abs(position_size) >= 1.0
    partial = (
        take_partial_profits
        and has_position
        and values.rsi < 80.0
        and values.rsi_one_bar_ago >= 80.0
        and close > average_entry_price
    )
    stop = has_position and close < stop_price
    hma_cross = (
        has_position
        and close > average_entry_price
        and values.hma < values.ema
        and values.hma_one_bar_ago >= values.ema_one_bar_ago
    )
    return ExitSignals(partial=partial, stop=stop, hma_cross=hma_cross)


def hard_stop_hit(low: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the long percent stop from the average entry."""
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


class MomentumMovingAverageConsolidationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ EMA, HMA, and RSI consolidation strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    moving_average_length: PositiveInt = 200
    rsi_length: PositiveInt = 13
    take_partial_profits: bool = True
    stop_loss_percent: PositiveFloat = 8.0
    hard_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 12
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.024


class MomentumMovingAverageConsolidation(Strategy):
    """Faithful hourly bar migration of FMZ strategy 439950.

    Changelog 2026-09-26: Strategy Refactor V3. Each of the at most two source
    entries (initial entry and RSI recovery add) is sized separately through the
    shared managed capital-fraction decision with the Runtime exposure snapshot,
    so the add counts the filled first leg; ``order_fraction`` replaces the
    fixed 5000 USDT notional. An added ``hard_stop_loss_pct`` stop from the
    actual average entry, the source trailing stop and HMA exits, and a
    position without an average entry cancel open orders and latch reduce-only
    closes until flat. A position found open without a recorded entry count
    (for example after a restart) is treated as fully pyramided.
    """

    def __init__(self, config: MomentumMovingAverageConsolidationConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.hard_stop_loss_pct < 100.0:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * MAX_ENTRIES > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x MAX_ENTRIES exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.bars: list[Bar] = []
        self.stop_price = 0.0
        self.entry_count = 0
        self._exit_pending = False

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
            self.bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self.bars.append(bar)
        position_size, average_entry_price = self._position_state()
        if position_size != 0.0 and self.entry_count == 0:
            # Restored position without a recorded entry count: allow no further adds.
            self.entry_count = MAX_ENTRIES
        if self._exit_pending:
            if self._latch_exit(position_size != 0.0):
                return
            position_size, average_entry_price = 0.0, 0.0
        elif position_size != 0.0 and (
            average_entry_price <= 0.0
            or hard_stop_hit(
                bar.low.as_double(),
                average_entry_price,
                float(self.config.hard_stop_loss_pct),
            )
        ):
            self._latch_exit(True)
            return
        if len(self.bars) < 2:
            return
        closes = [item.close.as_double() for item in self.bars]
        values = indicator_values(
            closes,
            moving_average_length=self.config.moving_average_length,
            rsi_length=self.config.rsi_length,
        )
        if values is None:
            return

        close = bar.close.as_double()
        self.stop_price = next_stop_price(
            self.stop_price,
            position_size=position_size,
            current_open=bar.open.as_double(),
            current_close=close,
            previous_close=self.bars[-2].close.as_double(),
            average_entry_price=average_entry_price,
            stop_loss_percent=self.config.stop_loss_percent,
        )
        exits = exit_signals(
            position_size=position_size,
            close=close,
            average_entry_price=average_entry_price,
            stop_price=self.stop_price,
            values=values,
            take_partial_profits=self.config.take_partial_profits,
        )
        if exits.stop or exits.hma_cross:
            self._latch_exit(True)
            return
        if exits.partial:
            self._submit_partial_close(position_size)

        if self.entry_count < MAX_ENTRIES and should_add(
            position_size,
            close,
            average_entry_price,
            values,
        ):
            self._submit_entry(close)
        elif self.entry_count < MAX_ENTRIES and should_enter(position_size, values):
            self._submit_entry(close)

    def _position_state(self) -> tuple[float, float]:
        """Return signed units and average entry price for the open position."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0, 0.0
        position = positions[0]
        quantity = position.quantity.as_double()
        signed_quantity = quantity if position.is_long else -quantity
        return signed_quantity, float(position.avg_px_open)

    def _submit_entry(self, close: float) -> None:
        """Submit one managed-size leg; the snapshot counts filled and reserved legs."""
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self.entry_count += 1

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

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

    def _submit_partial_close(self, position_size: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(abs(position_size) * 0.20, round_down=True)
        except ValueError:
            self.log.warning("Calculated partial-close quantity is outside instrument limits")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self.stop_price = 0.0
            self.entry_count = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bars.clear()
        self.stop_price = 0.0
        self.entry_count = 0
        self._exit_pending = False
