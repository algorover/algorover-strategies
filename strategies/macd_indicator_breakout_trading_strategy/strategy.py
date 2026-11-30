from __future__ import annotations

from datetime import timedelta
from typing import Literal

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

STRATEGY_SLUG = "macd-indicator-breakout-trading-strategy"


STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


def _validate_managed(config) -> None:
    """Reject configurations that break the static V3 sizing invariants."""
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction must not exceed max_total_exposure_fraction")


def _validate_stop(value: float, name: str = "stop_loss_pct") -> None:
    if not STOP_LOSS_PCT_MIN <= float(value) <= STOP_LOSS_PCT_MAX:
        raise ValueError(f"{name} must be within [{STOP_LOSS_PCT_MIN}, {STOP_LOSS_PCT_MAX}]")


SignalSide = Literal["long", "short"]
PositionSide = Literal["flat", "long", "short"]


def crossover_signal(previous_delta: float, delta: float) -> SignalSide | None:
    """Return the MACD histogram zero-cross direction used by the source."""
    if previous_delta <= 0.0 and delta > 0.0:
        return "long"
    if previous_delta >= 0.0 and delta < 0.0:
        return "short"
    return None


def exit_prices(
    side: SignalSide,
    close: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[float, float]:
    """Return stop and target prices derived from the signal-bar close."""
    stop_distance = close * stop_loss_percent / 100.0
    target_distance = close * take_profit_percent / 100.0
    if side == "long":
        return close - stop_distance, close + target_distance
    return close + stop_distance, close - target_distance


class _Macd:
    """Maintain the fast EMA, slow EMA, signal EMA, and histogram delta."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int) -> None:
        self.fast = ExponentialMovingAverage(fast_length)
        self.slow = ExponentialMovingAverage(slow_length)
        self.signal = ExponentialMovingAverage(signal_length)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def delta(self) -> float:
        return self.line - self.signal.value

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdIndicatorBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD histogram breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    stop_loss_percent: PositiveFloat = 10.0
    take_profit_percent: PositiveFloat = 50.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.002
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0029


class MacdIndicatorBreakoutStrategy(Strategy):
    """Bar-based migration of FMZ strategy 426492.

    Managed runtime contract (Strategy Refactor V3): one netting position. The source
    fixed 10 USD order notional is mapped to ``order_fraction`` 0.002 of
    ``initial_capital`` 5000 x leverage 1 and sized by the shared capital-fraction
    decision with the Runtime exposure snapshot (no account-balance reads). The
    source single netting reversal order (new quantity plus the open quantity) is
    replaced by a reduce-only close; the new side opens only once
    ``on_position_closed`` proves the account flat with nothing pending (same bar
    only). Percent stop/target exits cancel open orders and latch reduce-only closes
    until actually flat; missing levels after a restart are rebuilt from
    ``avg_px_open`` and a position without a strategy record is closed.
    """

    def __init__(self, config: MacdIndicatorBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        _validate_managed(config)
        _validate_stop(config.stop_loss_percent, "stop_loss_percent")

        self.instrument: Instrument | None = None
        self.macd = _Macd(config.fast_length, config.slow_length, config.signal_length)
        self.previous_delta: float | None = None
        self.active_side: SignalSide | None = None
        self.active_stop: float | None = None
        self.active_take_profit: float | None = None
        self.had_position = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        position_side = self._position_side()
        exiting = False
        if trade:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None
            self._synchronize_position(position_side)
            if self._exit_pending:
                exiting = self._latch_exit()
            elif position_side != "flat" and not self._has_pending():
                exiting = self._exit_if_triggered(position_side, high, low)

        self.macd.update_raw(close)
        if not self.macd.initialized:
            return

        delta = self.macd.delta
        previous_delta = self.previous_delta
        self.previous_delta = delta
        if not trade or previous_delta is None or exiting:
            return

        side = crossover_signal(previous_delta, delta)
        if side is None or self._has_pending():
            return

        self.active_side = side
        self.active_stop, self.active_take_profit = exit_prices(
            side,
            close,
            self.config.stop_loss_percent,
            self.config.take_profit_percent,
        )
        if side == position_side:
            return
        order_side = OrderSide.BUY if side == "long" else OrderSide.SELL
        if position_side != "flat":
            self._reverse(order_side, close)
        else:
            self._enter(order_side, close)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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

    def _exit_if_triggered(self, position_side: PositionSide, high: float, low: float) -> bool:
        """Check the percent stop/target; returns True when an exit latch started."""
        if self.active_stop is None or self.active_take_profit is None:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                # No recoverable entry (e.g. restart without a strategy record): close.
                self._latch_exit()
                return True
            self.active_stop, self.active_take_profit = exit_prices(
                position_side,
                entry,
                self.config.stop_loss_percent,
                self.config.take_profit_percent,
            )
        if position_side == "long":
            triggered = low <= self.active_stop or high >= self.active_take_profit
        else:
            triggered = high >= self.active_stop or low <= self.active_take_profit
        if triggered:
            self._latch_exit()
        return triggered

    def _position_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "long"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "short"
        return "flat"

    def _synchronize_position(self, position_side: PositionSide) -> None:
        if position_side == "flat":
            if self.had_position:
                self._reset_position_state()
            return
        self.had_position = True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _reset_position_state(self) -> None:
        self.active_side = None
        self.active_stop = None
        self.active_take_profit = None
        self.had_position = False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        self.previous_delta = None
        self._reset_position_state()
        self._exit_pending = False
        self._deferred_entry = None
