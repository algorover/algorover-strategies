from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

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


STRATEGY_SLUG = "optimized-atr-based-trend-v6-fixed-trend-capture"


PositionSide = Literal[-1, 0, 1]


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class PineRsi:
    """Calculate RSI using Pine's Wilder-smoothed gains and losses."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) == self.period:
                self._average_gain = sum(self._gains) / self.period
                self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = ((self.period - 1) * self._average_gain + gain) / self.period
            self._average_loss = ((self.period - 1) * self._average_loss + loss) / self.period
        if self._average_gain is not None and self._average_loss is not None:
            denominator = self._average_gain + self._average_loss
            self.value = 50.0 if denominator == 0.0 else 100.0 * self._average_gain / denominator
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None


class ExponentialMovingAverage:
    """Calculate Pine EMA seeded with the first source value."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self.value = None


class RollingMean:
    """Maintain a fixed-size simple moving average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        self._values.append(value)
        self.value = sum(self._values) / self.period if len(self._values) == self.period else None

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class Supertrend:
    """Calculate the confirmed-bar Supertrend line used by the source."""

    def __init__(self, factor: float, period: int) -> None:
        if factor <= 0.0:
            raise ValueError("factor must be positive")
        self.factor = factor
        self.atr = WilderAtr(period)
        self.value: float | None = None
        self._upper_band: float | None = None
        self._lower_band: float | None = None
        self._previous_close: float | None = None
        self._using_upper = True

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        self.atr.update(high, low, close)
        if self.atr.value is None:
            self._previous_close = close
            return
        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self.factor * self.atr.value
        basic_lower = midpoint - self.factor * self.atr.value
        previous_close = self._previous_close if self._previous_close is not None else close
        previous_upper = self._upper_band
        previous_lower = self._lower_band
        upper = basic_upper
        lower = basic_lower
        if previous_upper is not None and basic_upper >= previous_upper and previous_close <= previous_upper:
            upper = previous_upper
        if previous_lower is not None and basic_lower <= previous_lower and previous_close >= previous_lower:
            lower = previous_lower
        if self.value is None:
            self._using_upper = True
        elif self._using_upper:
            self._using_upper = close <= upper
        else:
            self._using_upper = close < lower
        self._upper_band = upper
        self._lower_band = lower
        self.value = upper if self._using_upper else lower
        self._previous_close = close

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self._upper_band = None
        self._lower_band = None
        self._previous_close = None
        self._using_upper = True


@dataclass(frozen=True)
class ExitLevels:
    """Return structure for the source's four ATR-derived exit prices."""

    take_profit: float
    fixed_stop: float
    trail_offset: float
    break_even_stop: float


def entry_signal(
    *,
    close: float,
    ema: float,
    supertrend: float,
    rsi: float,
    atr: float,
    atr_mean: float,
    atr_history: tuple[float, ...],
    tp_hit: bool,
) -> PositionSide:
    """Return 1 for long, -1 for short, or 0 for no confirmed entry."""
    atr_rising = len(atr_history) == 3 and atr > max(atr_history)
    trending = atr > atr_mean * 1.01 or atr_rising
    if tp_hit or not trending:
        return 0
    if close > ema and close > supertrend and rsi > 45.0:
        return 1
    if close < ema and close < supertrend and rsi < 45.0:
        return -1
    return 0


def build_exit_levels(
    *,
    side: PositionSide,
    close: float,
    average_price: float,
    atr: float,
    take_profit_multiplier: float,
    trailing_multiplier: float,
    stop_multiplier: float,
    break_even_multiplier: float,
) -> ExitLevels:
    """Build the literal stop, limit, trail offset, and break-even stop values."""
    if side not in (-1, 1):
        raise ValueError("side must be long or short")
    direction = float(side)
    return ExitLevels(
        take_profit=close + direction * atr * take_profit_multiplier,
        fixed_stop=close - direction * atr * trailing_multiplier * stop_multiplier,
        trail_offset=atr * trailing_multiplier,
        break_even_stop=average_price + direction * atr * break_even_multiplier,
    )


def exit_signal(*, side: PositionSide, high: float, low: float, levels: ExitLevels) -> bool:
    """Evaluate the source's literal exit prices against a completed bar."""
    if side == 1:
        return high >= levels.take_profit or low <= levels.fixed_stop or low <= levels.break_even_stop
    if side == -1:
        return low <= levels.take_profit or high >= levels.fixed_stop or high >= levels.break_even_stop
    return False


class OptimizedAtrBasedTrendV6FixedTrendCaptureConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 488901."""

    instrument_id: InstrumentId
    bar_type: BarType
    length_smma: PositiveInt = 8
    length_ema: PositiveInt = 50
    supertrend_factor: PositiveFloat = 2.0
    supertrend_length: PositiveInt = 5
    atr_length: PositiveInt = 14
    atr_smoothing: PositiveInt = 50
    atr_multiplier_tp: PositiveFloat = 5.0
    atr_multiplier_tsl: PositiveFloat = 3.5
    atr_stop_multiplier: PositiveFloat = 0.8
    break_even_multiplier: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    warmup_days: PositiveInt = 70
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.002232


class OptimizedAtrBasedTrendV6FixedTrendCaptureStrategy(Strategy):
    """Run the source ATR, Supertrend, EMA, RSI, and locked-entry lifecycle.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1 ETH ``quantity``). A reversal no longer submits one order sized old plus new: it
    closes reduce-only first and opens only in ``on_position_closed`` once flat with
    nothing pending, and the new side's pending ATR exit levels are armed on the next bar.
    The literal ATR exits (target, fixed stop and the average-entry break-even stop) are
    the loss exits; a position without exit levels (e.g. after a restart, where the entry
    ATR cannot be rebuilt from a preset distance) or without a strategy position record is
    closed. Exits cancel open orders and latch reduce-only closes until flat with nothing
    pending.
    """

    def __init__(self, config: OptimizedAtrBasedTrendV6FixedTrendCaptureConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.atr = WilderAtr(config.atr_length)
        self.atr_mean = RollingMean(config.atr_smoothing)
        self.ema = ExponentialMovingAverage(config.length_ema)
        self.rsi = PineRsi(config.rsi_length)
        self.supertrend = Supertrend(config.supertrend_factor, config.supertrend_length)
        self._atr_history: deque[float] = deque(maxlen=3)
        self._previous_bullish: bool | None = None
        self._previous_bearish: bool | None = None
        self._last_side: PositionSide = 0
        self._tp_hit = False
        self._has_closed_trade = False
        self._exit_levels: ExitLevels | None = None
        self._pending_entry_levels: ExitLevels | None = None
        self._pending_entry_side: PositionSide = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_atr_values = tuple(self._atr_history)
        self.atr.update(high, low, close)
        self.ema.update(close)
        self.rsi.update(close)
        self.supertrend.update(high, low, close)
        if self.atr.value is None:
            return
        self.atr_mean.update(self.atr.value)
        bullish = self.supertrend.value is not None and close > self.supertrend.value
        bearish = self.supertrend.value is not None and close < self.supertrend.value
        trend_flip = (
            self._previous_bullish is not None
            and self._previous_bearish is not None
            and ((bullish and not self._previous_bullish) or (bearish and not self._previous_bearish))
        )
        self._previous_bullish = bullish
        self._previous_bearish = bearish

        if allow_orders:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None
            side = self._current_side()
            if self._last_side != 0 and side == 0:
                self._has_closed_trade = True
                self._tp_hit = True
                self._exit_levels = None
            if (
                side != 0
                and side != self._last_side
                and self._pending_entry_levels is not None
                and self._pending_entry_side == side
            ):
                # Flat entries and close-then-open reversals arm the new side's levels.
                self._exit_levels = self._pending_entry_levels
                self._pending_entry_levels = None
            if self._has_closed_trade and side == 0:
                self._tp_hit = True
            if trend_flip:
                self._tp_hit = False

            busy = False
            unprotected = side != 0 and (self._exit_levels is None or not self._open_positions())
            if self._exit_pending or unprotected:
                busy = self._latch_exit(side != 0)
            if busy:
                pass
            elif self._exit_levels is not None and exit_signal(
                side=side,
                high=high,
                low=low,
                levels=self._exit_levels,
            ):
                self._latch_exit(True)
            elif not self._has_pending() and (
                self.atr_mean.value is not None
                and self.ema.value is not None
                and self.rsi.value is not None
                and self.supertrend.value is not None
            ):
                signal = entry_signal(
                    close=close,
                    ema=self.ema.value,
                    supertrend=self.supertrend.value,
                    rsi=self.rsi.value,
                    atr=self.atr.value,
                    atr_mean=self.atr_mean.value,
                    atr_history=previous_atr_values,
                    tp_hit=self._tp_hit,
                )
                if signal != 0:
                    average_price = self._average_price(side) if side != 0 else close
                    levels = build_exit_levels(
                        side=signal,
                        close=close,
                        average_price=average_price,
                        atr=self.atr.value,
                        take_profit_multiplier=self.config.atr_multiplier_tp,
                        trailing_multiplier=self.config.atr_multiplier_tsl,
                        stop_multiplier=self.config.atr_stop_multiplier,
                        break_even_multiplier=self.config.break_even_multiplier,
                    )
                    self._exit_levels = levels if side == signal else None
                    self._pending_entry_levels = levels if side != signal else None
                    self._pending_entry_side = signal if side != signal else 0
                    self._submit_market_target(signal, close)
            self._last_side = side
        self._atr_history.append(self.atr.value)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_positions(self):
        """Return open positions owned by this strategy and instrument."""
        return self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )

    def _average_price(self, side: PositionSide) -> float:
        positions = self._open_positions()
        if not positions:
            raise ValueError("open position is required")
        total_quantity = sum(position.quantity.as_double() for position in positions)
        if total_quantity <= 0.0:
            raise ValueError("open position quantity must be positive")
        return sum(
            position.avg_px_open * position.quantity.as_double() for position in positions
        ) / total_quantity

    def _submit_market_target(self, target: PositionSide, price: float) -> None:
        """Open from flat, or close the opposite side first and open once flat."""
        current_side = self._current_side()
        if current_side == target:
            return
        order_side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if current_side != 0:
            self._flip(order_side, price)
            return
        self._enter(order_side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.atr_mean.reset()
        self.ema.reset()
        self.rsi.reset()
        self.supertrend.reset()
        self._atr_history.clear()
        self._previous_bullish = None
        self._previous_bearish = None
        self._last_side = 0
        self._tp_hit = False
        self._has_closed_trade = False
        self._exit_levels = None
        self._pending_entry_levels = None
        self._pending_entry_side = 0
        self._exit_pending = False
        self._deferred_entry = None
