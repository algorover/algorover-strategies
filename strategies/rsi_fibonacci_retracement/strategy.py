from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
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


PositionSide = Literal[-1, 0, 1]

STRATEGY_SLUG = "rsi-fibonacci-retracement"


def average_stop_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class FibonacciChannel:
    """Calculate the source VWMA and population-deviation channel."""

    def __init__(self, length: int, multiplier: float, level: float) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        if level <= 0.0:
            raise ValueError("level must be positive")
        self.length = length
        self.multiplier = multiplier
        self.level = level
        self._samples: deque[tuple[float, float]] = deque(maxlen=length)
        self.basis: float | None = None
        self.upper_level: float | None = None
        self.upper_outer: float | None = None
        self.lower_level: float | None = None
        self.lower_outer: float | None = None

    def update(self, source: float, volume: float) -> None:
        self._samples.append((source, volume))
        if len(self._samples) < self.length:
            return
        total_volume = sum(item_volume for _, item_volume in self._samples)
        if total_volume <= 0.0:
            self._clear_values()
            return
        basis = sum(value * item_volume for value, item_volume in self._samples) / total_volume
        mean = sum(value for value, _ in self._samples) / self.length
        deviation = self.multiplier * sqrt(
            sum((value - mean) ** 2 for value, _ in self._samples) / self.length,
        )
        level_offset = 0.001 * self.level * deviation
        self.basis = basis
        self.upper_level = basis + level_offset
        self.upper_outer = basis + deviation
        self.lower_level = basis - level_offset
        self.lower_outer = basis - deviation

    def _clear_values(self) -> None:
        self.basis = None
        self.upper_level = None
        self.upper_outer = None
        self.lower_level = None
        self.lower_outer = None

    def reset(self) -> None:
        self._samples.clear()
        self._clear_values()


def source_signals(
    *,
    rsi_two_bars_ago: float,
    rsi_previous_bar: float,
    low: float,
    high: float,
    lower_outer: float,
    lower_target: float,
    upper_outer: float,
    upper_target: float,
    oversold: float,
    overbought: float,
) -> tuple[bool, bool]:
    """Return source entry flags as ``(open_long, open_short)``."""
    crossed_above_oversold = rsi_two_bars_ago <= oversold < rsi_previous_bar
    crossed_below_overbought = rsi_two_bars_ago >= overbought > rsi_previous_bar
    open_long = low < lower_outer and crossed_above_oversold and high < lower_target
    open_short = high > upper_outer and crossed_below_overbought and low > upper_target
    return open_long, open_short


def exit_triggered(
    *,
    side: PositionSide,
    low: float,
    high: float,
    take_profit: float | None,
    stop_price: float | None,
) -> bool:
    """Return whether the previously active limit or stop was crossed."""
    if side == 1:
        return (take_profit is not None and high >= take_profit) or (
            stop_price is not None and low <= stop_price
        )
    if side == -1:
        return (take_profit is not None and low <= take_profit) or (
            stop_price is not None and high >= stop_price
        )
    return False


class RsiFibonacciRetracementConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 436784."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 1.5
    avg_stop_loss_pct: PositiveFloat = 1.5
    rsi_length: PositiveInt = 14
    oversold: float = 30.0
    overbought: float = 70.0
    fibonacci_length: PositiveInt = 200
    fibonacci_multiplier: PositiveFloat = 3.0
    fibonacci_level: PositiveFloat = 764.0
    warmup_days: PositiveInt = 10
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 100.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 100.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiFibonacciRetracementStrategy(Strategy):
    """Trade delayed RSI reversals outside a VWMA Fibonacci channel.

    Changelog 2026-09-26: Strategy Refactor V3. The former cash size ``order_cash`` is a
    managed ``order_fraction`` of ``initial_capital x leverage`` (100000 / (1000 x 100) =
    1.0) sized through the shared capital-fraction decision with the Runtime exposure
    snapshot. A reversing entry first closes the open position reduce-only and opens the
    new side only from ``on_position_closed`` once flat with nothing pending. The source
    stop (``stop_loss_pct``) is re-anchored to the previous close every bar and does not
    bound the loss from entry, so ``avg_stop_loss_pct`` adds a loss exit from the actual
    average fill on completed bars; it (or a position without an average entry, e.g.
    after a restart) cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiFibonacciRetracementConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.avg_stop_loss_pct < 100.0:
            raise ValueError("avg_stop_loss_pct must be at least 0.1 and below 100")
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self.channel = FibonacciChannel(
            config.fibonacci_length,
            config.fibonacci_multiplier,
            config.fibonacci_level,
        )
        self._rsi_history: deque[float] = deque(maxlen=3)
        self._last_side: PositionSide = 0
        self._take_profit: float | None = None
        self._stop_price: float | None = None
        self._exit_pending = False
        self._loss_exit_latched = False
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
        low = bar.low.as_double()
        high = bar.high.as_double()
        source = (high + low + close) / 3.0
        self.rsi.update_raw(close)
        self.channel.update(source, bar.volume.as_double())
        if self.rsi.initialized:
            self._rsi_history.append(self.rsi.value * 100.0)

        side = self._current_side()
        if side != self._last_side:
            self._capture_position_transition(side, close)
        if not allow_orders:
            self._last_side = side
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._loss_exit_latched or (side != 0 and self._average_stop_required(side, bar)):
            if self._latch_exit(side != 0):
                self._last_side = side
                return

        if exit_triggered(
            side=side,
            low=low,
            high=high,
            take_profit=self._take_profit,
            stop_price=self._stop_price,
        ):
            if not self._exit_pending:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._exit_pending = True
            self._last_side = side
            return

        if side != 0:
            stop_fraction = self.config.stop_loss_pct / 100.0
            self._stop_price = close * (1.0 - stop_fraction if side == 1 else 1.0 + stop_fraction)

        values_ready = (
            len(self._rsi_history) == 3
            and self.channel.lower_outer is not None
            and self.channel.lower_level is not None
            and self.channel.upper_outer is not None
            and self.channel.upper_level is not None
        )
        if values_ready and not self._exit_pending:
            open_long, open_short = source_signals(
                # Pine's crossover(rsi[1], threshold) evaluates the two
                # completed RSI values preceding the current signal bar.
                rsi_two_bars_ago=self._rsi_history[0],
                rsi_previous_bar=self._rsi_history[1],
                low=low,
                high=high,
                lower_outer=self.channel.lower_outer,
                lower_target=self.channel.lower_level,
                upper_outer=self.channel.upper_outer,
                upper_target=self.channel.upper_level,
                oversold=self.config.oversold,
                overbought=self.config.overbought,
            )
            if open_long:
                self._submit_market_target(1, close)
            elif open_short:
                self._submit_market_target(-1, close)
        self._last_side = side

    def _capture_position_transition(self, side: PositionSide, close: float) -> None:
        """Capture fixed profit target when a submitted entry becomes a position."""
        self._exit_pending = False
        if side == 1:
            self._take_profit = self.channel.lower_level
            self._stop_price = close * (1.0 - self.config.stop_loss_pct / 100.0)
        elif side == -1:
            self._take_profit = self.channel.upper_level
            self._stop_price = close * (1.0 + self.config.stop_loss_pct / 100.0)
        else:
            self._take_profit = None
            self._stop_price = None

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_target(self, target: PositionSide, close: float) -> None:
        """Open, or close the opposite position first and open once flat; no pyramiding."""
        current_side = self._current_side()
        if target == current_side:
            return
        if current_side != 0:
            self._deferred_entry = (target, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(target, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._loss_exit_latched or self._current_side() != 0 or self._has_pending():
            return
        self._enter(target, price)

    def _enter(self, target: PositionSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _average_stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return average_stop_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(),
            float(self.config.avg_stop_loss_pct),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._loss_exit_latched = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._loss_exit_latched = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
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
        self.rsi.reset()
        self.channel.reset()
        self._rsi_history.clear()
        self._last_side = 0
        self._take_profit = None
        self._stop_price = None
        self._exit_pending = False
        self._loss_exit_latched = False
        self._deferred_entry = None
