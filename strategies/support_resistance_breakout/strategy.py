from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "support-resistance-breakout"


@dataclass(frozen=True)
class SupportResistanceSignal:
    """Return structure for one completed bar's signal evaluation."""

    trend: int
    enter_long: bool
    enter_short: bool
    close_long: bool
    close_short: bool


class SupportResistanceSignalState:
    """Reproduce the FMZ rolling fractal support and resistance calculation."""

    def __init__(self, length: int = 21) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.reset()

    def reset(self) -> None:
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._high_flags: deque[int] = deque(maxlen=self.length)
        self._low_flags: deque[int] = deque(maxlen=self.length)
        self._high_values: deque[float] = deque(maxlen=self.length)
        self._low_values: deque[float] = deque(maxlen=self.length)
        self._low_center: float | None = None
        self._low_resistance: float | None = None
        self._high_center: float | None = None
        self._high_support: float | None = None
        self._trend = 0
        self._bars_seen = 0

    def update(self, high: float, low: float, close: float) -> SupportResistanceSignal:
        """Update state and return entry and exit booleans for the completed bar."""
        high_flag = 0
        low_flag = 0
        high_value = 0.0
        low_value = 0.0

        # Pine evaluates indices five through one and intentionally ignores the current high and low.
        if self._bars_seen > 5 and len(self._highs) == 5:
            if (
                self._highs[0] < self._highs[1] < self._highs[2]
                and self._highs[2] > self._highs[3] > self._highs[4]
            ):
                high_flag = 1
                high_value = self._highs[2]
            if (
                self._lows[0] > self._lows[1] > self._lows[2]
                and self._lows[2] < self._lows[3] < self._lows[4]
            ):
                low_flag = 1
                low_value = self._lows[2]

        self._high_flags.append(high_flag)
        self._low_flags.append(low_flag)
        self._high_values.append(high_value)
        self._low_values.append(low_value)

        spread = 0.0
        if len(self._high_flags) == self.length:
            high_count = sum(self._high_flags)
            low_count = sum(self._low_flags)
            if high_count > 0 and low_count > 0:
                spread = abs(
                    sum(self._high_values) / high_count
                    - sum(self._low_values) / low_count
                )

        if low_flag and spread > 0.0:
            self._low_center = low_value
            self._low_resistance = low_value + spread
        if high_flag and spread > 0.0:
            self._high_center = high_value
            self._high_support = high_value - spread

        if self._low_resistance is not None and self._high_support is not None:
            if close > self._low_resistance and close > self._high_support:
                self._trend = 1
            elif close < self._low_resistance and close < self._high_support:
                self._trend = -1

        enter_long = (
            self._trend == 1
            and self._high_center is not None
            and close > self._high_center
        )
        enter_short = (
            self._trend == -1
            and self._low_center is not None
            and close < self._low_center
        )
        signal = SupportResistanceSignal(
            trend=self._trend,
            enter_long=enter_long,
            enter_short=enter_short,
            close_long=self._trend == -1,
            close_short=self._trend == 1,
        )

        self._highs.append(high)
        self._lows.append(low)
        self._bars_seen += 1
        return signal


class SupportResistanceBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the fractal support and resistance breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 21
    warmup_days: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SupportResistanceBreakout(Strategy):
    """Trade breakouts of rolling fractal support and resistance levels.

    Changelog 2026-09-26 (Strategy Refactor V3): opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (replacing the account-balance ``notional_fraction``). A signal against an open
    position closes it reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches until
    flat with nothing pending. ``on_stop`` cancels orders and closes reduce-only.
    """

    def __init__(self, config: SupportResistanceBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_state = SupportResistanceSignalState(config.length)
        self._exit_pending = False
        self._deferred_entry = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._update_signal(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        exiting = (is_long and signal.close_long) or (is_short and signal.close_short)
        price = bar.close.as_double()
        side = None
        if signal.enter_long and not is_long:
            side = OrderSide.BUY
        elif signal.enter_short and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # The source closes and enters on the same bar; close reduce-only first and
            # open the new side only once actually flat with nothing pending.
            if side is not None:
                self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, price)

    def _update_signal(self, bar: Bar) -> SupportResistanceSignal:
        return self.signal_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_state.reset()
