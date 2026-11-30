from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SignalDirection = Literal["long", "short"]
STRATEGY_SLUG = "dual-macd-stoch-rsi"


def entry_direction(
    *,
    fast_delta: float,
    slow_delta: float,
    close: float,
    high: float,
    previous_close: float,
    high_two_bars_ago: float,
    low: float,
    low_two_bars_ago: float,
    stoch_k: float,
    stoch_d: float,
    buy_trigger: float,
    sell_trigger: float,
) -> SignalDirection | None:
    """Return the source entry direction without adding filters."""
    up_denominator = previous_close + high_two_bars_ago
    down_denominator = previous_close + low_two_bars_ago
    if up_denominator == 0.0 or down_denominator == 0.0:
        return None
    uptrend = (close + high) / up_denominator
    downtrend = (close + low) / down_denominator
    # PineScript treats the numeric K value as a boolean in both source clauses.
    k_is_true = stoch_k != 0.0
    if (
        fast_delta > 0.0
        and slow_delta > 0.0
        and uptrend > 1.0
        and k_is_true
        and stoch_d < buy_trigger
        and stoch_k > stoch_d
    ):
        return "long"
    if (
        fast_delta < 0.0
        and slow_delta < 0.0
        and downtrend < 1.0
        and k_is_true
        and stoch_d > sell_trigger
        and stoch_k < stoch_d
    ):
        return "short"
    return None


def short_stop_price(average_entry: float, tick_size: float, loss_ticks: int) -> float:
    """Return the fixed short stop derived from PineScript loss ticks."""
    return average_entry + tick_size * loss_ticks


class _Sma:
    """Maintain a fixed-window simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return sum(self.values) / len(self.values)

    def update_raw(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _Macd:
    """Reproduce an EMA-line and SMA-signal PineScript MACD."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = _Sma(signal_period)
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


class _Rsi:
    """Reproduce PineScript RSI using Wilder moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.seed_gains: deque[float] = deque(maxlen=period)
        self.seed_losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update_raw(self, value: float) -> None:
        if self.previous is None:
            self.previous = value
            return
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            self.average_gain += (gain - self.average_gain) / self.period
            self.average_loss += (loss - self.average_loss) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 50.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = None


class _StochRsi:
    """Reproduce the source StochRSI followed by K and D smoothing."""

    def __init__(self, rsi_period: int, stoch_period: int, smooth_k: int, smooth_d: int) -> None:
        self.rsi = _Rsi(rsi_period)
        self.rsi_window: deque[float] = deque(maxlen=stoch_period)
        self.k_average = _Sma(smooth_k)
        self.d_average = _Sma(smooth_d)

    @property
    def initialized(self) -> bool:
        return self.k_average.initialized and self.d_average.initialized

    @property
    def k(self) -> float:
        return self.k_average.value

    @property
    def d(self) -> float:
        return self.d_average.value

    def update_raw(self, value: float) -> None:
        self.rsi.update_raw(value)
        if not self.rsi.initialized:
            return
        assert self.rsi.value is not None
        self.rsi_window.append(self.rsi.value)
        if len(self.rsi_window) < self.rsi_window.maxlen:
            return
        lowest = min(self.rsi_window)
        highest = max(self.rsi_window)
        stochastic = 0.0 if highest == lowest else 100.0 * (self.rsi.value - lowest) / (highest - lowest)
        self.k_average.update_raw(stochastic)
        if self.k_average.initialized:
            self.d_average.update_raw(self.k_average.value)

    def reset(self) -> None:
        self.rsi.reset()
        self.rsi_window.clear()
        self.k_average.reset()
        self.d_average.reset()


class DualMacdStochRsiStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual MACD and StochRSI strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 21
    signal_length: PositiveInt = 9
    second_fast_length: PositiveInt = 31
    second_slow_length: PositiveInt = 63
    second_signal_length: PositiveInt = 30
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 11
    stoch_length: PositiveInt = 11
    buy_trigger: PositiveFloat = 90.0
    sell_trigger: PositiveFloat = 20.0
    short_stop_loss_ticks: PositiveInt = 9000
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.015013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.018


class DualMacdStochRsiStrategy(Strategy):
    """Bar-based migration of FMZ strategy 427613.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (managed ``order_fraction`` replaces the source fixed order
    quantity). An opposite signal closes the open position reduce-only first and defers
    the new entry until ``on_position_closed`` proves the account flat with no pending
    orders (the source reversed in one netting order sized as position plus quantity).
    The source short loss-ticks stop is kept; the added ``stop_loss_pct`` loss exit (not
    in the source) protects both sides from the actual average entry price. Stop exits
    latch (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMacdStochRsiStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("The first MACD fast length must be below its slow length")
        if config.second_fast_length >= config.second_slow_length:
            raise ValueError("The second MACD fast length must be below its slow length")
        if config.buy_trigger > 100.0 or config.sell_trigger > 100.0:
            raise ValueError("StochRSI triggers must not exceed one hundred")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.fast_macd = _Macd(config.fast_length, config.slow_length, config.signal_length)
        self.slow_macd = _Macd(
            config.second_fast_length,
            config.second_slow_length,
            config.second_signal_length,
        )
        self.stoch_rsi = _StochRsi(
            config.rsi_length,
            config.stoch_length,
            config.smooth_k,
            config.smooth_d,
        )
        self.closes: deque[float] = deque(maxlen=2)
        self.highs: deque[float] = deque(maxlen=2)
        self.lows: deque[float] = deque(maxlen=2)
        self.active_short_stop: float | None = None
        self.short_stop_pending = False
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        self._synchronize_short_stop()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and (
            (is_short and self.active_short_stop is not None and high >= self.active_short_stop)
            or self._stop_hit(high, low, is_long=is_long)
        ):
            self._exit_pending = True

        direction = self._advance(bar, trade=True)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if direction is None or self._has_pending():
            return
        self._submit_entry(direction, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _advance(self, bar: Bar, *, trade: bool) -> SignalDirection | None:
        """Update source indicators; return the entry direction for a tradable bar."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.fast_macd.update_raw(close)
        self.slow_macd.update_raw(close)
        self.stoch_rsi.update_raw(close)
        ready = (
            self.fast_macd.initialized
            and self.slow_macd.initialized
            and self.stoch_rsi.initialized
            and len(self.closes) == 2
        )
        direction = None
        if ready and trade:
            direction = entry_direction(
                fast_delta=self.fast_macd.delta,
                slow_delta=self.slow_macd.delta,
                close=close,
                high=high,
                previous_close=self.closes[-1],
                high_two_bars_ago=self.highs[-2],
                low=low,
                low_two_bars_ago=self.lows[-2],
                stoch_k=self.stoch_rsi.k,
                stoch_d=self.stoch_rsi.d,
                buy_trigger=self.config.buy_trigger,
                sell_trigger=self.config.sell_trigger,
            )
        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)
        return direction

    def _submit_entry(
        self, direction: SignalDirection, price: float, *, is_long: bool, is_short: bool,
    ) -> None:
        if direction == "long" and is_long:
            return
        if direction == "short" and is_short:
            self.short_stop_pending = True
            return
        side = OrderSide.BUY if direction == "long" else OrderSide.SELL
        if is_long or is_short:
            self._defer_flip(side, price)
            return
        self._enter(side, price)

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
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
        self.active_short_stop = None
        self.short_stop_pending = side == OrderSide.SELL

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _synchronize_short_stop(self) -> None:
        if not self._is_short():
            self.active_short_stop = None
            return
        if not self.short_stop_pending or self.instrument is None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        tick_size = self.instrument.price_increment.as_double()
        self.active_short_stop = short_stop_price(
            positions[0].avg_px_open,
            tick_size,
            self.config.short_stop_loss_ticks,
        )
        self.short_stop_pending = False

    def _is_short(self) -> bool:
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_macd.reset()
        self.slow_macd.reset()
        self.stoch_rsi.reset()
        self.closes.clear()
        self.highs.clear()
        self.lows.clear()
        self.active_short_stop = None
        self.short_stop_pending = False
        self._exit_pending = False
        self._deferred_entry = None
