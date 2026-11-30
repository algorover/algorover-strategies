from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-robot-trading-strategy"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def macd_robot_action(
    previous_entry_macd: float,
    entry_macd: float,
    enter_long_line: float,
    previous_exit_macd: float,
    previous_signal: float,
    exit_macd: float,
    signal: float,
    position: str,
) -> str | None:
    """Return the long-only action defined by the two FMZ crossover expressions."""
    if position == "FLAT" and crossover(
        previous_entry_macd,
        enter_long_line,
        entry_macd,
        enter_long_line,
    ):
        return "ENTER_LONG"
    if (
        position == "LONG"
        and crossover(previous_exit_macd, previous_signal, exit_macd, signal)
        and signal > 0.0
    ):
        return "EXIT_LONG"
    return None


def stop_price(entry_price: float, stop_loss_percent: float) -> float:
    """Return the FMZ stop price, where the input is expressed in percent units."""
    return entry_price * (1.0 - stop_loss_percent / 100.0)


class _SimpleMovingAverage:
    """Provide the optional PineScript SMA behavior without extension-type introspection."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        self.value = sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0


class _Macd:
    """Calculate a MACD line and its independently selectable signal average."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        *,
        simple_oscillator: bool,
        simple_signal: bool,
    ) -> None:
        average_type = _SimpleMovingAverage if simple_oscillator else ExponentialMovingAverage
        signal_type = _SimpleMovingAverage if simple_signal else ExponentialMovingAverage
        self.fast = average_type(fast_period)
        self.slow = average_type(slow_period)
        self.signal = signal_type(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdRobotTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving all representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 12
    slow_ma_period: PositiveInt = 26
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    simple_oscillator: bool = False
    simple_signal: bool = False
    enter_long_line: float = -0.00045
    close_long_line: float = 0.0001
    stop_loss_percent: PositiveFloat = 0.05
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.015013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0181


class MacdRobotTradingStrategy(Strategy):
    """Bar-based migration of FMZ strategy 435768.

    Managed runtime contract: one long position, entries only when flat; openings go
    only through the shared capital-fraction decision with the Runtime exposure snapshot
    (replaces the source fixed quantity of 1 contract). The source reduce-only stop-market
    order is attached on each entry fill at ``stop_loss_percent`` below the fill. After a
    restart, a long position without a resting reduce-only stop gets the stop rebuilt from
    the cached position's actual average entry; if that level is already breached, or the
    position has no strategy record, it is closed. Every exit latches: cancel open orders,
    keep closing reduce-only until actually flat with nothing pending; no entry meanwhile.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart stop rebuild and
    exit latch.
    """

    def __init__(self, config: MacdRobotTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_ma_period >= config.slow_ma_period:
            raise ValueError("Entry MACD fast period must be less than slow period")
        if config.fast_length >= config.slow_length:
            raise ValueError("Exit MACD fast length must be less than slow length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.entry_macd = _Macd(
            config.fast_ma_period,
            config.slow_ma_period,
            9,
            simple_oscillator=False,
            simple_signal=False,
        )
        self.exit_macd = _Macd(
            config.fast_length,
            config.slow_length,
            config.signal_length,
            simple_oscillator=config.simple_oscillator,
            simple_signal=config.simple_signal,
        )
        self.previous_entry_macd: float | None = None
        self.previous_exit_macd: float | None = None
        self.previous_signal: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        action = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()
        unprotected = (
            in_position
            and not self._exit_pending
            and not self._ensure_stop(close, is_long=is_long)
        )
        if self._exit_pending or unprotected or (in_position and action == "EXIT_LONG"):
            if self._latch_exit(in_position):
                return
            in_position = False
        if action == "ENTER_LONG" and not in_position and not self._has_pending():
            self._enter_long(close)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        close = bar.close.as_double()
        self.entry_macd.update_raw(close)
        self.exit_macd.update_raw(close)
        if not self.entry_macd.initialized or not self.exit_macd.initialized:
            return None

        entry_macd = self.entry_macd.line
        exit_macd = self.exit_macd.line
        signal = self.exit_macd.signal.value
        previous_entry_macd = self.previous_entry_macd
        previous_exit_macd = self.previous_exit_macd
        previous_signal = self.previous_signal
        self.previous_entry_macd = entry_macd
        self.previous_exit_macd = exit_macd
        self.previous_signal = signal
        if (
            not trade
            or previous_entry_macd is None
            or previous_exit_macd is None
            or previous_signal is None
            or self._has_inflight_orders()
        ):
            return None

        return macd_robot_action(
            previous_entry_macd,
            entry_macd,
            self.config.enter_long_line,
            previous_exit_macd,
            previous_signal,
            exit_macd,
            signal,
            self._position(),
        )

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        return "FLAT"

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self._has_inflight_orders()
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        """Attach the FMZ fixed stop immediately after a long entry fill."""
        if event.order_side != OrderSide.BUY or self.instrument is None:
            return
        trigger_price = self.instrument.make_price(
            stop_price(event.last_px.as_double(), self.config.stop_loss_percent),
        )
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=event.last_qty,
            trigger_price=trigger_price,
            reduce_only=True,
        )
        self.submit_order(stop_order)

    def _ensure_stop(self, close: float, *, is_long: bool) -> bool:
        """Keep a reduce-only stop on the open long; rebuild it after a restart.

        Returns False when the position cannot be protected and must be closed.
        """
        if not is_long:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        if self._has_inflight_orders():
            return True
        for order in self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            if order.is_reduce_only and order.side == OrderSide.SELL:
                return True
        pct = float(self.config.stop_loss_percent)
        # Level already breached (scaled by 100 to keep the exact boundary): close now.
        if close * 100.0 <= entry * (100.0 - pct):
            return False
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=positions[0].quantity,
                trigger_price=self.instrument.make_price(stop_price(entry, pct)),
                reduce_only=True,
            ),
        )
        return True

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.entry_macd.reset()
        self.exit_macd.reset()
        self.previous_entry_macd = None
        self.previous_exit_macd = None
        self.previous_signal = None
        self._exit_pending = False
        self._deferred_entry = None
