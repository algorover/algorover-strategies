from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "enhanced-trend-following-ml"


def _pine_round(value: float) -> int:
    """Round a non-negative value with Pine's half-up behavior."""
    return floor(value + 0.5)


def _entry_signals(
    previous_short: float,
    previous_long: float,
    short_value: float,
    long_value: float,
    rsi_value: float,
    threshold: float,
) -> tuple[bool, bool]:
    """Return the Pine-equivalent long and short entry signals."""
    ml_signal = _pine_round(rsi_value / 100.0)
    crossover = short_value > long_value and previous_short <= previous_long
    crossunder = short_value < long_value and previous_short >= previous_long
    return (
        crossover and ml_signal > threshold,
        crossunder and ml_signal < (1.0 - threshold),
    )


class EnhancedTrendFollowingMlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 20
    long_length: PositiveInt = 50
    atr_period: PositiveInt = 14
    stop_loss_multiplier: PositiveFloat = 2.0
    ml_confidence_threshold: float = 0.5
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class EnhancedTrendFollowingMl(Strategy):
    """SMA crossover strategy with rounded-RSI confirmation and an ATR stop.

    This is a bar-based port of FMZ strategy 468309. The source's persistent
    trailing-stop variables initialize from an unavailable position average and
    remain undefined, so only its effective fixed ATR stop is reproduced here.
    The "ML" signal is the source's rounded RSI(14); no trained model is used.

    Managed runtime contract: one netting position sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes reduce-only first
    and opens the new side, arming its ATR stop, only once flat with no working orders
    (dropped at the next bar). The existing ATR stop fixed at entry is kept as the loss
    exit; a hit cancels orders and latches reduce-only closes until actually flat. A
    position found without a recorded stop (e.g. after a restart) has it rebuilt from
    its average fill and the current ATR, or is closed when ATR is not ready.
    """

    def __init__(self, config: EnhancedTrendFollowingMlConfig) -> None:
        super().__init__(config)
        if not 0.0 <= float(config.ml_confidence_threshold) <= 1.0:
            raise ValueError("ml_confidence_threshold must be between 0 and 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_multiplier < 0.1:
            raise ValueError("stop_loss_multiplier must be at least 0.1")

        self.instrument: Instrument | None = None
        self._short_ma = SimpleMovingAverage(int(config.short_length))
        self._long_ma = SimpleMovingAverage(int(config.long_length))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._previous_close: float | None = None
        self._rsi_gains: deque[float] = deque(maxlen=14)
        self._rsi_losses: deque[float] = deque(maxlen=14)
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if not self._exit_pending and in_position and self._stop_price <= 0.0:
            self._rebuild_stop(long=is_long)
        if not self._exit_pending and in_position and self._stop_hit(bar, long=is_long):
            self._stop_price = 0.0
            self._exit_pending = True

        signals = self._advance(bar)
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(in_position)
            return
        if signals is None or self._has_pending():
            return
        long_signal, short_signal, atr_value = signals

        # The source closes an existing position on a repeated same-direction cross.
        if (is_long and long_signal) or (is_short and short_signal):
            self.close_all_positions(instrument_id, reduce_only=True)
            self._stop_price = 0.0
            return

        close = bar.close.as_double()
        distance = atr_value * float(self.config.stop_loss_multiplier)
        if long_signal:
            side, stop = OrderSide.BUY, close - distance
        elif short_signal:
            side, stop = OrderSide.SELL, close + distance
        else:
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._stop_price = 0.0
            self._pending_reversal = (side, close, stop)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, close, stop)

    def _rebuild_stop(self, *, long: bool) -> None:
        """Restart without a recorded stop: rebuild it from the average fill and ATR."""
        average = self._average_fill()
        if average is None or not self._atr.initialized:
            self._exit_pending = True
            return
        distance = float(self._atr.value) * float(self.config.stop_loss_multiplier)
        self._stop_price = average - distance if long else average + distance
        if self._stop_price <= 0.0:
            self._exit_pending = True

    def _advance(self, bar: Bar) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._short_ma.update_raw(close)
        self._long_ma.update_raw(close)
        self._atr.update_raw(high, low, close)
        rsi_value = self._update_rsi(close)
        if not self._short_ma.initialized or not self._long_ma.initialized or not self._atr.initialized:
            return None
        if rsi_value is None:
            return None

        short_value = float(self._short_ma.value)
        long_value = float(self._long_ma.value)
        if self._previous_short is None or self._previous_long is None:
            self._previous_short = short_value
            self._previous_long = long_value
            return None
        signals = _entry_signals(
            self._previous_short,
            self._previous_long,
            short_value,
            long_value,
            rsi_value,
            float(self.config.ml_confidence_threshold),
        )
        self._previous_short = short_value
        self._previous_long = long_value
        return signals[0], signals[1], float(self._atr.value)

    def _update_rsi(self, close: float) -> float | None:
        """Update a Wilder RSI(14), matching the source's fixed RSI period."""
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        period = 14
        if self._average_gain is None or self._average_loss is None:
            self._rsi_gains.append(gain)
            self._rsi_losses.append(loss)
            if len(self._rsi_gains) < period:
                return None
            self._average_gain = sum(self._rsi_gains) / period
            self._average_loss = sum(self._rsi_losses) / period
        else:
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period
        if self._average_loss == 0.0:
            return 100.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _stop_hit(self, bar: Bar, *, long: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        if long:
            return bar.low.as_double() <= self._stop_price
        return bar.high.as_double() >= self._stop_price

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._stop_price = stop

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._short_ma.reset()
        self._long_ma.reset()
        self._atr.reset()
        self._previous_short = None
        self._previous_long = None
        self._previous_close = None
        self._rsi_gains.clear()
        self._rsi_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._pending_reversal = None
