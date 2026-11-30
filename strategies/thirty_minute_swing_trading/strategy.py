from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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


STRATEGY_SLUG = "thirty-minute-swing-trading"


def pine_round(value: float) -> int:
    """Apply PineScript rounding to positive values, avoiding Python banker's rounding."""
    if value < 0:
        raise ValueError("period conversion value cannot be negative")
    return math.floor(value + 0.5)


def weighted_moving_average(values: tuple[float, ...], period: int) -> float:
    """Return Pine WMA, rejecting invalid periods or undersized windows."""
    if period <= 0:
        raise ValueError("WMA period must be positive")
    if len(values) < period:
        raise ValueError("WMA input window is too short")
    window = values[-period:]
    denominator = period * (period + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def slope_signal(previous_hull: float, current_hull: float) -> str:
    """Go long when source n1 > n2, otherwise short, including equality."""
    return "LONG" if current_hull > previous_hull else "SHORT"


class HullSlopeState:
    """Reproduce source `wma(2*wma(close,n/2)-wma(close,n),sqrt(n))`."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("Hull period must be positive")
        self.period = period
        self.half_period = max(1, pine_round(period / 2.0))
        self.root_period = max(1, pine_round(math.sqrt(period)))
        self.closes: deque[float] = deque(maxlen=period)
        self.differences: deque[float] = deque(maxlen=self.root_period)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        """Add a close and return the current Hull value after full warm-up, else None."""
        self.closes.append(close)
        if len(self.closes) < self.period:
            return None
        closes = tuple(self.closes)
        half = weighted_moving_average(closes, self.half_period)
        full = weighted_moving_average(closes, self.period)
        self.differences.append(2.0 * half - full)
        if len(self.differences) < self.root_period:
            return None
        self.value = weighted_moving_average(tuple(self.differences), self.root_period)
        return self.value

    def reset(self) -> None:
        """Clear calculation windows."""
        self.__init__(self.period)


class ThirtyMinuteSwingTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 426824 parameters; non-period indicator and stop inputs are unused by source trades."""

    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 70
    rsi_length: PositiveInt = 14
    oversold: PositiveInt = 70
    overbought: PositiveInt = 30
    fast_length: PositiveInt = 59
    fast_length_long: PositiveInt = 82
    slow_length: PositiveInt = 96
    slow_length_long: PositiveInt = 95
    stop_loss_input: PositiveInt = 75
    warmup_days: PositiveInt = 21
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767095


class ThirtyMinuteSwingTrading(Strategy):
    """Faithful FMZ 426824 Hull-slope reversal using the source backtest's two-hour bars.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source fixed
    ``quantity`` 1 BTC at venue leverage 10 maps to ``order_fraction`` at the
    benchmark-window median close). A slope reversal closes reduce-only first and opens
    the new side only in ``on_position_closed`` once flat with no pending orders, instead
    of the source double-quantity order. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: ThirtyMinuteSwingTradingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.hull = HullSlopeState(config.period)
        self.previous_hull: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if not allow_orders or signal is None or self._has_pending():
            return
        if (signal == "LONG" and is_long) or (signal == "SHORT" and is_short):
            return
        side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the old side reduce-only first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _update(self, bar: Bar) -> str | None:
        current = self.hull.update(bar.close.as_double())
        if current is None:
            return None
        signal = slope_signal(self.previous_hull, current) if self.previous_hull is not None else None
        self.previous_hull = current
        return signal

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

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.hull.reset()
        self.previous_hull = None
        self._exit_pending = False
        self._deferred_entry = None
