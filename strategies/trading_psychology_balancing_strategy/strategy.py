from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "trading-psychology-balancing-strategy"


class _ExponentialMovingAverage:
    """Calculate an EMA seeded by the first available value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None
        self.count = 0

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self._alpha * value + (1.0 - self._alpha) * self.value
        self.count += 1
        return self.value

    @property
    def initialized(self) -> bool:
        return self.count >= self.period

    def reset(self) -> None:
        self.value = None
        self.count = 0


class _ParabolicSar:
    """Calculate the source strategy's non-adaptive Parabolic SAR."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start

        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


class _SqueezeOscillator:
    """Calculate the TTM linear-regression oscillator used for entries."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._sources: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float, source: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        self._sources.append(source)
        if len(self._sources) < self.period:
            return None
        midpoint = (max(self._highs) + min(self._lows)) / 2.0
        source_average = sum(self._sources) / self.period
        values = [value - (midpoint + source_average) / 2.0 for value in self._sources]
        return _linear_regression_endpoint(values)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._sources.clear()


def _linear_regression_endpoint(values: list[float]) -> float:
    """Return the least-squares line value at the newest sample."""

    count = len(values)
    x_mean = (count - 1) / 2.0
    y_mean = sum(values) / count
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    if denominator == 0.0:
        return values[-1]
    slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values)) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (count - 1)


def _crosses_above(previous_value: float, previous_level: float, value: float, level: float) -> bool:
    """Return whether a value crossed strictly above a potentially moving level."""

    return previous_value <= previous_level and value > level


def _crosses_below(previous_value: float, previous_level: float, value: float, level: float) -> bool:
    """Return whether a value crossed strictly below a potentially moving level."""

    return previous_value >= previous_level and value < level


@dataclass(frozen=True)
class _EntryDecision:
    """Describe an entry direction and its frozen stop and target prices."""

    side: OrderSide
    stop_price: float
    take_profit_price: float


def _entry_decision(
    side: OrderSide,
    close: float,
    high: float,
    low: float,
    recent_high: float,
    recent_low: float,
    stop_multiplier: float,
    backup_multiplier: float,
    risk_reward_ratio: float,
) -> _EntryDecision:
    """Return source-compatible stop and take-profit prices for a new entry."""

    if side == OrderSide.BUY:
        stop = high * backup_multiplier if recent_low == low else recent_low * stop_multiplier
        risk_fraction = 1.0 - stop / close
        target = close * (1.0 + risk_fraction * risk_reward_ratio)
    else:
        inverse_multiplier = 1.0 + (1.0 - backup_multiplier)
        stop = high * inverse_multiplier if recent_high == high else recent_high * (2.0 - stop_multiplier)
        risk_fraction = 1.0 - close / stop
        target = close * (1.0 - risk_fraction * risk_reward_ratio)
    return _EntryDecision(side=side, stop_price=stop, take_profit_price=target)


class TradingPsychologyBalancingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    high_low_stop_multiplier: PositiveFloat = 0.98
    high_low_stop_backup_multiplier: PositiveFloat = 0.98
    high_low_lookback: PositiveInt = 20
    risk_reward_ratio: PositiveFloat = 1.125
    ema_length: PositiveInt = 100
    ttm_length: PositiveInt = 20
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    warmup_days: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class TradingPsychologyBalancingStrategy(Strategy):
    """Trade simultaneous PSAR and TTM zero-line crosses in the EMA trend.

    Entry stops and risk-reward targets are frozen from the signal bar. Exits
    occur only when completed closes cross those levels, matching the source's
    close-based semantics rather than intrabar high-low touches.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source fixed
    ``trade_size`` 1 BTC maps to ``order_fraction`` 0.639393 of ``initial_capital`` 100000 at
    leverage 1 (median BTCUSDT daily close 63939.3 over 2026-05-22..2026-08-20). Exits are
    reduce-only through a persistent latch (cancel open orders, keep closing until flat
    with nothing pending). Because the frozen source stop can sit above the entry close
    and is lost on restart, an added ``stop_loss_pct`` breach from the actual average fill
    (``avg_px_open``) on a completed bar also exits; a position without a strategy record
    is closed the same way. Stopping the strategy now cancels orders and closes.
    """

    def __init__(self, config: TradingPsychologyBalancingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.high_low_stop_multiplier > 1.0 or config.high_low_stop_backup_multiplier > 1.0:
            raise ValueError("stop multipliers must not exceed 1.0")
        if config.psar_start > config.psar_maximum:
            raise ValueError("psar_start must not exceed psar_maximum")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = _ExponentialMovingAverage(int(config.ema_length))
        self._sar = _ParabolicSar(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_maximum),
        )
        self._oscillator = _SqueezeOscillator(int(config.ttm_length))
        self._highs: deque[float] = deque(maxlen=int(config.high_low_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.high_low_lookback))
        self._previous_source: float | None = None
        self._previous_sar: float | None = None
        self._previous_oscillator: float | None = None
        self._previous_close: float | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        previous_close = self._previous_close
        signal = self._advance(bar)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        net_position = 1.0 if is_long else (-1.0 if is_short else 0.0)
        # Source frozen stop/target exits, plus the V3 percent stop from the actual fill,
        # which also protects a position whose frozen levels were lost on restart.
        risk_exit = in_position and (
            self._loss_hit(high, low, is_long=is_long)
            or self._should_exit(previous_close, close, net_position)
        )
        if self._exit_pending or risk_exit:
            self._clear_exit_levels()
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position or signal is None or self._has_pending():
            return

        decision = _entry_decision(
            signal,
            close,
            high,
            low,
            max(self._highs),
            min(self._lows),
            float(self.config.high_low_stop_multiplier),
            float(self.config.high_low_stop_backup_multiplier),
            float(self.config.risk_reward_ratio),
        )
        if self._submit_entry(decision.side, close):
            self._stop_price = decision.stop_price
            self._take_profit_price = decision.take_profit_price

    def _advance(self, bar: Bar) -> OrderSide | None:
        source = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous_source = self._previous_source
        previous_sar = self._previous_sar
        previous_oscillator = self._previous_oscillator
        ema = self._ema.update(source)
        sar = self._sar.update(high, low, source)
        oscillator = self._oscillator.update(high, low, source)
        self._highs.append(high)
        self._lows.append(low)

        signal = None
        if (
            self._ema.initialized
            and previous_source is not None
            and previous_sar is not None
            and sar is not None
            and previous_oscillator is not None
            and oscillator is not None
        ):
            if (
                source > ema
                and _crosses_above(previous_source, previous_sar, source, sar)
                and _crosses_above(previous_oscillator, 0.0, oscillator, 0.0)
            ):
                signal = OrderSide.BUY
            elif (
                source < ema
                and _crosses_below(previous_source, previous_sar, source, sar)
                and _crosses_below(previous_oscillator, 0.0, oscillator, 0.0)
            ):
                signal = OrderSide.SELL

        self._previous_source = source
        self._previous_sar = sar
        self._previous_oscillator = oscillator
        self._previous_close = source
        return signal

    def _should_exit(self, previous_close: float | None, close: float, net_position: float) -> bool:
        if (
            net_position == 0.0
            or previous_close is None
            or self._stop_price is None
            or self._take_profit_price is None
        ):
            return False
        if net_position > 0.0:
            return _crosses_below(previous_close, self._stop_price, close, self._stop_price) or _crosses_above(
                previous_close,
                self._take_profit_price,
                close,
                self._take_profit_price,
            )
        return _crosses_above(previous_close, self._stop_price, close, self._stop_price) or _crosses_below(
            previous_close,
            self._take_profit_price,
            close,
            self._take_profit_price,
        )

    def _submit_entry(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_exit_levels(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._sar.reset()
        self._oscillator.reset()
        self._highs.clear()
        self._lows.clear()
        self._previous_source = None
        self._previous_sar = None
        self._previous_oscillator = None
        self._previous_close = None
        self._clear_exit_levels()
        self._exit_pending = False
