from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "dynamic-moving-average-trend-trading-strategy"

class PineEma:
    """Calculate an EMA with Pine's SMA seed after a complete window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Return the current EMA, or None while the seed is incomplete."""
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value

        alpha = 2.0 / (self.period + 1.0)
        self.value += alpha * (value - self.value)
        return self.value

    def reset(self) -> None:
        """Clear the seed and recursive value."""
        self._seed.clear()
        self.value = None


class PineRsi:
    """Calculate Pine-style RSI using Wilder moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._gains: deque[float] = deque(maxlen=period)
        self._losses: deque[float] = deque(maxlen=period)
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        """Return RSI after enough price changes have accumulated."""
        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period

        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        """Clear all price and Wilder-average state."""
        self._previous = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None


def population_band_width(values: deque[float], multiplier: float) -> float | None:
    """Return the full Bollinger width using Pine's biased deviation."""
    if len(values) < values.maxlen:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return 2.0 * multiplier * sqrt(variance)


def explosion_signal(
    *,
    previous_macd: float | None,
    macd: float | None,
    sensitivity: float,
    band_width: float | None,
    rsi: float | None,
    rsi_threshold: float,
) -> str | None:
    """Return LONG or EXIT_LONG for the source explosion conditions."""
    if previous_macd is None or macd is None or band_width is None:
        return None
    delta = (macd - previous_macd) * sensitivity
    if delta > band_width and rsi is not None and rsi > rsi_threshold:
        return "LONG"
    if -delta > band_width:
        return "EXIT_LONG"
    return None


class DynamicMovingAverageTrendTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only MACD explosion strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    sensitivity: PositiveFloat = 150.0
    fast_ema_period: PositiveInt = 20
    slow_ema_period: PositiveInt = 40
    channel_period: PositiveInt = 20
    band_multiplier: PositiveFloat = 1.5
    rsi_period: PositiveInt = 14
    rsi_threshold: float = 40.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 65
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class DynamicMovingAverageTrendTradingStrategy(Strategy):
    """Trade the FMZ long-only SmoothedWaddah signal on completed bars.

    Heikin-Ashi close equals the source bar OHLC4 value. The same OHLC4
    sequence feeds both MACD EMAs and the Bollinger width, while RSI uses the
    regular close. The source defines no stop-loss or take-profit rule.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the fixed ``quantity`` is replaced by
    ``order_fraction``). An added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending; no entry happens on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct
    loss exit and exit latch.
    """

    def __init__(self, config: DynamicMovingAverageTrendTradingStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self._fast_ema = PineEma(config.fast_ema_period)
        self._slow_ema = PineEma(config.slow_ema_period)
        self._rsi = PineRsi(config.rsi_period)
        self._channel: deque[float] = deque(maxlen=config.channel_period)
        self._previous_macd: float | None = None
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if not 0.0 <= self.config.rsi_threshold <= 100.0:
            raise ValueError("rsi_threshold must be between 0 and 100")
        required_days = max(
            self.config.slow_ema_period + 1,
            self.config.channel_period,
            self.config.rsi_period + 1,
        )
        if self.config.warmup_days < required_days:
            raise ValueError("warmup_days does not cover the indicator history")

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._process_bar(bar, trade=False)
                return
        self._process_bar(bar, trade=True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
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

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        heikin_ashi_close = (open_price + high + low + close) / 4.0

        fast = self._fast_ema.update(heikin_ashi_close)
        slow = self._slow_ema.update(heikin_ashi_close)
        macd = fast - slow if fast is not None and slow is not None else None
        self._channel.append(heikin_ashi_close)
        band_width = population_band_width(self._channel, self.config.band_multiplier)
        rsi = self._rsi.update(close)
        signal = explosion_signal(
            previous_macd=self._previous_macd,
            macd=macd,
            sensitivity=self.config.sensitivity,
            band_width=band_width,
            rsi=rsi,
            rsi_threshold=self.config.rsi_threshold,
        )
        if macd is not None:
            self._previous_macd = macd
        if not trade or signal is None or self._has_pending_orders():
            return
        if signal == "LONG":
            self._enter_long(close)
        else:
            self._exit_long()

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        if self.cache.positions_open(instrument_id=self.config.instrument_id):
            return
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _exit_long(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions and positions[0].is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._exit_pending = False
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._rsi.reset()
        self._channel.clear()
        self._previous_macd = None
