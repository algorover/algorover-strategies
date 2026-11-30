from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-trend-lines-intelligent-tracking"


def _ema(previous: float | None, value: float, period: int) -> float:
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return previous + alpha * (value - previous)


def _linreg_endpoint(values: list[float]) -> float:
    """Return the least-squares line value at the newest observation."""
    size = len(values)
    if size == 0:
        raise ValueError("values must not be empty")
    if size == 1:
        return values[0]
    sum_x = size * (size - 1) / 2.0
    sum_x2 = size * (size - 1) * (2 * size - 1) / 6.0
    sum_y = sum(values)
    sum_xy = sum(index * value for index, value in enumerate(values))
    denominator = size * sum_x2 - sum_x * sum_x
    slope = (size * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / size
    return intercept + slope * (size - 1)


class _SignalState:
    """Incrementally reproduces the Pine TEMA, LSMA, ATR, and trail series."""

    def __init__(self, fast_length: int, slow_length: int, atr_period: int, atr_multiplier: float) -> None:
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.closes: deque[float] = deque(maxlen=slow_length)
        self.trails: deque[float] = deque(maxlen=50)
        self.previous_close: float | None = None
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.ema1: float | None = None
        self.ema2: float | None = None
        self.ema3: float | None = None
        self.atr: float | None = None
        self.trail: float = 0.0

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, float]:
        previous_close = self.previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        if self.atr is None:
            self.atr = true_range
        else:
            self.atr += (true_range - self.atr) / self.atr_period

        self.ema1 = _ema(self.ema1, close, self.fast_length)
        self.ema2 = _ema(self.ema2, self.ema1, self.fast_length)
        self.ema3 = _ema(self.ema3, self.ema2, self.fast_length)
        fast = 3.0 * self.ema1 - 3.0 * self.ema2 + self.ema3

        self.closes.append(close)
        slow = _linreg_endpoint(list(self.closes)) if len(self.closes) == self.slow_length else None

        distance = self.atr_multiplier * self.atr
        previous_trail = self.trail
        if previous_close is not None and close < previous_trail and previous_close < previous_trail:
            self.trail = min(previous_trail, close + distance)
        elif close > previous_trail:
            self.trail = close - distance
        else:
            self.trail = close + distance
        self.trails.append(self.trail)
        trail_high = max(self.trails)

        cross_up = False
        cross_down = False
        if slow is not None and self.previous_fast is not None and self.previous_slow is not None:
            cross_up = self.previous_fast <= self.previous_slow and fast > slow
            cross_down = self.previous_fast >= self.previous_slow and fast < slow
        if slow is not None:
            self.previous_fast = fast
            self.previous_slow = slow
        self.previous_close = close
        return cross_up and trail_high < close, cross_down, trail_high

    def reset(self) -> None:
        self.__init__(self.fast_length, self.slow_length, self.atr_period, self.atr_multiplier)


def _long_exit_reason(
    close: float,
    entry_price: float,
    trail_high: float,
    cross_down: bool,
    stop_loss_pct: float,
) -> str | None:
    if close < trail_high:
        return "atr_trail"
    if cross_down:
        return "trend_cross"
    # Scaled by 100 so an exact boundary close is not missed by float rounding.
    if close * 100.0 < entry_price * (100.0 - stop_loss_pct):
        return "fixed_stop"
    return None


class DualTrendLinesIntelligentTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 25
    slow_length: PositiveInt = 100
    take_profit_1_pct: PositiveFloat = 15.0
    take_profit_1_qty_pct: PositiveFloat = 20.0
    take_profit_2_pct: PositiveFloat = 30.0
    take_profit_2_qty_pct: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 5.0
    atr_multiplier: PositiveFloat = 3.5
    atr_period: PositiveInt = 8
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualTrendLinesIntelligentTracking(Strategy):
    """Long-only four-hour TEMA/LSMA crossover strategy from FMZ 432889.

    The entry requires a 25-period TEMA cross above a 100-period LSMA while
    price is above the highest recursive ATR trail from the last 50 bars.
    Positions close on the trail, the reverse trend cross, or the fixed stop.
    Two independent profit levels each reduce the original position once.

    Strategy Refactor V3: the entry is sized only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The fixed stop and
    both profit levels are measured from the actual average fill (``avg_px_open``);
    partial take-profits are reduce-only and capped by the actual open quantity. Every
    full exit cancels open orders and closes reduce-only through a persistent latch
    until the account is flat with nothing pending; no entry is taken on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, actual-fill exits,
    reduce-only partial exits capped by the position, and exit latch.
    """

    def __init__(self, config: DualTrendLinesIntelligentTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_1_qty_pct + config.take_profit_2_qty_pct > 100.0:
            raise ValueError("combined take-profit quantity must be <= 100 percent")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            int(config.fast_length),
            int(config.slow_length),
            int(config.atr_period),
            float(config.atr_multiplier),
        )
        self._entry_price: float | None = None
        self._entry_quantity: float | None = None
        self._tp1_taken = False
        self._tp2_taken = False
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_signal, cross_down, trail_high = self._advance(bar)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = not self.portfolio.is_flat(self.config.instrument_id)

        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = is_long = False

        if in_position:
            position = self._position()
            if not is_long or position is None or float(position.avg_px_open) <= 0.0:
                # Short or net position without a strategy position record: exit, never hold unprotected.
                self._clear_position_state()
                self._latch_exit(True)
                return
            self._entry_price = float(position.avg_px_open)
            if self._entry_quantity is None:
                self._entry_quantity = float(position.quantity)
            reason = _long_exit_reason(
                close,
                self._entry_price,
                trail_high,
                cross_down,
                float(self.config.stop_loss_pct),
            )
            if reason is not None:
                self._clear_position_state()
                self._latch_exit(True)
                return
            self._take_profits(bar.high.as_double(), float(position.quantity))
            return

        if self._entry_price is not None:
            self._clear_position_state()
        if entry_signal and not self._has_pending():
            self._enter(close)

    def _position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar) -> tuple[bool, bool, float]:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self._entry_price = price
        # The actual filled quantity is read from the position on the next bar.
        self._entry_quantity = None
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _take_profits(self, high: float, open_quantity: float) -> None:
        if self._entry_price is None or self._entry_quantity is None:
            return
        entry = self._entry_price
        if not self._tp1_taken and high * 100.0 >= entry * (100.0 + self.config.take_profit_1_pct):
            open_quantity -= self._submit_reduction(float(self.config.take_profit_1_qty_pct), open_quantity)
            self._tp1_taken = True
        if not self._tp2_taken and high * 100.0 >= entry * (100.0 + self.config.take_profit_2_pct):
            self._submit_reduction(float(self.config.take_profit_2_qty_pct), open_quantity)
            self._tp2_taken = True

    def _submit_reduction(self, quantity_pct: float, open_quantity: float) -> float:
        """Reduce-only partial close of the actual entry quantity, capped by the open position."""
        assert self.instrument is not None
        assert self._entry_quantity is not None
        target = min(self._entry_quantity * quantity_pct / 100.0, open_quantity)
        try:
            quantity = self.instrument.make_qty(target, round_down=True)
        except ValueError:
            return 0.0
        if quantity.as_double() <= 0.0:
            return 0.0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        return quantity.as_double()

    def _quantity(self, price: float):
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

    def _clear_position_state(self) -> None:
        self._entry_price = None
        self._entry_quantity = None
        self._tp1_taken = False
        self._tp2_taken = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._clear_position_state()
        self._exit_pending = False
