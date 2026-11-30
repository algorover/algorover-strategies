from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-reverse-trend-tracking-strategy"


def _stop_breached(
    entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Return True when a completed bar breaches the percent stop from the actual entry.

    Compared scaled by 100 so an exact touch is not missed through float rounding; an
    unknown entry fails closed (exit rather than hold unprotected).
    """
    if entry is None:
        return True
    if is_long:
        return low * 100.0 <= entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= entry * (100.0 + stop_loss_pct)


class _RollingMean:
    """Calculate a fixed-window mean and report when the window is ready."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._values: deque[float] = deque(maxlen=length)
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        if len(self._values) == self._length:
            self._sum -= self._values[0]
        self._values.append(value)
        self._sum += value
        if len(self._values) < self._length:
            return None
        return self._sum / self._length

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _ExponentialMovingAverage:
    """Calculate an EMA seeded by its first available input value."""

    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self._value: float | None = None

    def update(self, value: float) -> float:
        if self._value is None:
            self._value = value
        else:
            self._value = self._alpha * value + (1.0 - self._alpha) * self._value
        return self._value

    def reset(self) -> None:
        self._value = None


def _reversal_position(
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast_stochastic: float,
    slow_stochastic: float,
    level: float,
    previous_position: int,
) -> int:
    """Return the stateful Pine Reversal123 position for one completed bar."""
    if (
        close_two_bars_ago < previous_close
        and close > previous_close
        and fast_stochastic < slow_stochastic
        and fast_stochastic > level
    ):
        return 1
    if (
        close_two_bars_ago > previous_close
        and close < previous_close
        and fast_stochastic > slow_stochastic
        and fast_stochastic < level
    ):
        return -1
    return previous_position


def _ma_cross_position(
    simple_average: float,
    exponential_average: float,
    previous_position: int,
) -> int:
    """Return the stateful Pine MACross position for one completed bar."""
    if exponential_average < simple_average:
        return 1
    if exponential_average > simple_average:
        return -1
    return previous_position


def _combined_position(reversal_position: int, ma_position: int, reverse: bool) -> int:
    """Return the actionable position only when both source systems agree."""
    position = reversal_position if reversal_position == ma_position else 0
    return -position if reverse else position


class _ComboSignalState:
    """Maintain the recursive indicator and position state used by the Pine source."""

    def __init__(
        self,
        stochastic_length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        ma_length: int,
        ema_length: int,
        reverse: bool,
    ) -> None:
        self._stochastic_length = stochastic_length
        self._highs: deque[float] = deque(maxlen=stochastic_length)
        self._lows: deque[float] = deque(maxlen=stochastic_length)
        self._closes: deque[float] = deque(maxlen=3)
        self._fast_smoothing = _RollingMean(k_smoothing)
        self._slow_smoothing = _RollingMean(d_length)
        self._close_sma = _RollingMean(ma_length)
        self._sma_ema = _ExponentialMovingAverage(ema_length)
        self._level = level
        self._reverse = reverse
        self._reversal_position = 0
        self._ma_position = 0

    def update(self, high: float, low: float, close: float) -> int | None:
        """Update one bar and return -1, 0, or 1 once both systems are ready."""
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        fast_stochastic: float | None = None
        slow_stochastic: float | None = None
        if len(self._highs) == self._stochastic_length:
            highest = max(self._highs)
            lowest = min(self._lows)
            # Pine yields no stochastic value when the rolling range is zero.
            if highest != lowest:
                raw_stochastic = 100.0 * (close - lowest) / (highest - lowest)
                fast_stochastic = self._fast_smoothing.update(raw_stochastic)
                if fast_stochastic is not None:
                    slow_stochastic = self._slow_smoothing.update(fast_stochastic)

        simple_average = self._close_sma.update(close)
        exponential_average = (
            self._sma_ema.update(simple_average) if simple_average is not None else None
        )

        reversal_ready = (
            len(self._closes) == 3
            and fast_stochastic is not None
            and slow_stochastic is not None
        )
        if reversal_ready:
            self._reversal_position = _reversal_position(
                close_two_bars_ago=self._closes[0],
                previous_close=self._closes[1],
                close=self._closes[2],
                fast_stochastic=fast_stochastic,
                slow_stochastic=slow_stochastic,
                level=self._level,
                previous_position=self._reversal_position,
            )

        ma_ready = simple_average is not None and exponential_average is not None
        if ma_ready:
            self._ma_position = _ma_cross_position(
                simple_average,
                exponential_average,
                self._ma_position,
            )

        if not reversal_ready or not ma_ready:
            return None
        return _combined_position(
            self._reversal_position,
            self._ma_position,
            self._reverse,
        )

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._fast_smoothing.reset()
        self._slow_smoothing.reset()
        self._close_sma.reset()
        self._sma_ema.reset()
        self._reversal_position = 0
        self._ma_position = 0


class DualMovingAverageCrossoverReverseTrendTrackingStrategyConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    ma_length: PositiveInt = 10
    ema_length: PositiveInt = 10
    reverse_trading: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 25000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00244584
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.003


class DualMovingAverageCrossoverReverseTrendTrackingStrategy(Strategy):
    """Trade the combined FMZ Reversal123 and SMA-to-EMA position states.

    FMZ strategy 437658 enters only when both recursive systems agree. A zero
    combined signal closes any position, while an opposite non-zero signal
    reverses the position.

    Strategy Refactor V3: the source fixed ``trade_size`` is replaced by the shared
    managed capital-fraction decision with the Runtime exposure snapshot. An
    opposite signal closes reduce-only first and opens the new side only from
    ``on_position_closed`` once flat with nothing pending. The source defines no
    stop-loss; V3 adds ``stop_loss_pct`` from the actual average entry price,
    checked on completed bars, with a persistent reduce-only exit latch.
    """

    def __init__(
        self,
        config: DualMovingAverageCrossoverReverseTrendTrackingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _ComboSignalState(
            stochastic_length=int(config.stochastic_length),
            k_smoothing=int(config.k_smoothing),
            d_length=int(config.d_length),
            level=float(config.level),
            ma_length=int(config.ma_length),
            ema_length=int(config.ema_length),
            reverse=config.reverse_trading,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        target = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if target is None or self._has_pending():
            return
        self._apply_target(target, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _update_signal(self, bar: Bar) -> int | None:
        """Update source state and return the target signed position."""
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        return _stop_breached(
            self._entry_reference(), bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct), is_long=is_long,
        )

    def _apply_target(self, target: int, price: float, *, is_long: bool, is_short: bool) -> None:
        if target == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_reference(self) -> float | None:
        """Return the actual average entry price of the strategy position, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        return entry if entry > 0.0 else None

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot (never assumes flat)."""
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
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
