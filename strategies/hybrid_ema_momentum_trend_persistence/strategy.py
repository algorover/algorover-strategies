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


class _Sma:
    """Return an arithmetic mean after receiving a complete window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        if len(self._values) < self.period:
            return None
        return self._sum / self.period

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _Ema:
    """Apply Pine-style exponential smoothing from the first valid value."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _Rma:
    """Seed Wilder smoothing with a complete simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed = _Sma(period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = self._seed.update(value)
        else:
            self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.reset()
        self.value = None


class _Atr:
    """Calculate true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.previous_close: float | None = None
        self._rma = _Rma(period)

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        return self._rma.update(true_range)

    def reset(self) -> None:
        self.previous_close = None
        self._rma.reset()


class _Rsi:
    """Calculate RSI from Wilder-smoothed close changes."""

    def __init__(self, period: int) -> None:
        self.previous_close: float | None = None
        self._up = _Rma(period)
        self._down = _Rma(period)

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        average_up = self._up.update(max(change, 0.0))
        average_down = self._down.update(max(-change, 0.0))
        if average_up is None or average_down is None:
            return None
        if average_down == 0.0:
            return 100.0
        if average_up == 0.0:
            return 0.0
        relative_strength = average_up / average_down
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self._up.reset()
        self._down.reset()


class _Supertrend:
    """Maintain the recursive bands used by Pine's SuperTrend."""

    def __init__(self, factor: float, atr_period: int) -> None:
        self.factor = factor
        self._atr = _Atr(atr_period)
        self._upper: float | None = None
        self._lower: float | None = None
        self._line: float | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        atr = self._atr.update(high, low, close)
        if atr is None:
            self._previous_close = close
            return None

        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self.factor * atr
        basic_lower = midpoint - self.factor * atr
        previous_upper = self._upper
        previous_lower = self._lower
        previous_line = self._line
        previous_close = self._previous_close

        if (
            previous_upper is None
            or basic_upper < previous_upper
            or (previous_close is not None and previous_close > previous_upper)
        ):
            self._upper = basic_upper
        if (
            previous_lower is None
            or basic_lower > previous_lower
            or (previous_close is not None and previous_close < previous_lower)
        ):
            self._lower = basic_lower

        assert self._upper is not None
        assert self._lower is not None
        if previous_line is None or previous_upper is None:
            self._line = self._upper
        elif previous_line == previous_upper:
            self._line = self._upper if close <= self._upper else self._lower
        else:
            self._line = self._lower if close >= self._lower else self._upper
        self._previous_close = close
        return self._line

    def reset(self) -> None:
        self._atr.reset()
        self._upper = None
        self._lower = None
        self._line = None
        self._previous_close = None


def _cross_over(current_left: float, current_right: float, previous: tuple[float, float] | None) -> bool:
    return previous is not None and previous[0] <= previous[1] and current_left > current_right


def _cross_under(current_left: float, current_right: float, previous: tuple[float, float] | None) -> bool:
    return previous is not None and previous[0] >= previous[1] and current_left < current_right


class _SignalState:
    """Evaluate all source entry and exit conditions once per completed bar."""

    def __init__(
        self,
        fast_ema_period: int,
        slow_ema_period: int,
        trend_ema_period: int,
        atr_period: int,
        atr_ema_period: int,
        rsi_period: int,
        rsi_ema_period: int,
        volume_ema_period: int,
        supertrend_factor: float,
        supertrend_atr_period: int,
        cooldown_minutes: int,
        rsi_entry_offset: float,
        rsi_exit_offset: float,
        volume_multiplier: float,
        supertrend_exit_multiplier: float,
    ) -> None:
        self._fast_ema = _Ema(fast_ema_period)
        self._slow_ema = _Ema(slow_ema_period)
        self._trend_ema = _Ema(trend_ema_period)
        self._atr = _Atr(atr_period)
        self._atr_ema = _Ema(atr_ema_period)
        self._rsi = _Rsi(rsi_period)
        self._rsi_ema = _Ema(rsi_ema_period)
        self._volume_ema = _Ema(volume_ema_period)
        self._supertrend = _Supertrend(supertrend_factor, supertrend_atr_period)
        self.cooldown_ms = cooldown_minutes * 60 * 1000
        self.rsi_entry_offset = rsi_entry_offset
        self.rsi_exit_offset = rsi_exit_offset
        self.volume_multiplier = volume_multiplier
        self.supertrend_exit_multiplier = supertrend_exit_multiplier
        self.last_trade_time_ms: int | None = None
        self._previous_ema_pair: tuple[float, float] | None = None
        self._previous_rsi_exit_pair: tuple[float, float] | None = None
        self._previous_supertrend_exit_pair: tuple[float, float] | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp_ms: int,
    ) -> tuple[bool, bool]:
        fast_ema = self._fast_ema.update(close)
        slow_ema = self._slow_ema.update(close)
        trend_ema = self._trend_ema.update(close)
        atr = self._atr.update(high, low, close)
        rsi = self._rsi.update(close)
        volume_ema = self._volume_ema.update(volume)
        supertrend = self._supertrend.update(high, low, close)
        atr_ema = self._atr_ema.update(atr) if atr is not None else None
        rsi_ema = self._rsi_ema.update(rsi) if rsi is not None else None

        ema_pair = (fast_ema, slow_ema)
        ema_cross_up = _cross_over(fast_ema, slow_ema, self._previous_ema_pair)
        ema_cross_down = _cross_under(fast_ema, slow_ema, self._previous_ema_pair)
        self._previous_ema_pair = ema_pair

        rsi_cross_down = False
        supertrend_cross_down = False
        if rsi is not None and rsi_ema is not None:
            rsi_exit_pair = (rsi, rsi_ema - self.rsi_exit_offset)
            rsi_cross_down = _cross_under(rsi_exit_pair[0], rsi_exit_pair[1], self._previous_rsi_exit_pair)
            self._previous_rsi_exit_pair = rsi_exit_pair
        if supertrend is not None:
            supertrend_exit_pair = (close, supertrend * self.supertrend_exit_multiplier)
            supertrend_cross_down = _cross_under(
                supertrend_exit_pair[0],
                supertrend_exit_pair[1],
                self._previous_supertrend_exit_pair,
            )
            self._previous_supertrend_exit_pair = supertrend_exit_pair

        cooldown_ready = (
            self.last_trade_time_ms is None
            or timestamp_ms - self.last_trade_time_ms >= self.cooldown_ms
        )
        entry = bool(
            ema_cross_up
            and rsi is not None
            and rsi_ema is not None
            and supertrend is not None
            and atr is not None
            and atr_ema is not None
            and rsi > rsi_ema + self.rsi_entry_offset
            and close > supertrend
            and close > trend_ema
            and volume > volume_ema * self.volume_multiplier
            and atr > atr_ema
            and cooldown_ready
        )
        if entry:
            self.last_trade_time_ms = timestamp_ms
        return entry, ema_cross_down or rsi_cross_down or supertrend_cross_down

    def reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._trend_ema.reset()
        self._atr.reset()
        self._atr_ema.reset()
        self._rsi.reset()
        self._rsi_ema.reset()
        self._volume_ema.reset()
        self._supertrend.reset()
        self.last_trade_time_ms = None
        self._previous_ema_pair = None
        self._previous_rsi_exit_pair = None
        self._previous_supertrend_exit_pair = None


STRATEGY_SLUG = "hybrid-ema-momentum-trend-persistence"


class HybridEmaMomentumTrendPersistenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 21
    slow_ema_period: PositiveInt = 55
    trend_ema_period: PositiveInt = 200
    atr_period: PositiveInt = 14
    atr_ema_period: PositiveInt = 48
    rsi_period: PositiveInt = 14
    rsi_ema_period: PositiveInt = 14
    volume_ema_period: PositiveInt = 20
    supertrend_factor: PositiveFloat = 3.0
    supertrend_atr_period: PositiveInt = 14
    cooldown_minutes: PositiveInt = 360
    rsi_entry_offset: PositiveFloat = 10.0
    rsi_exit_offset: PositiveFloat = 15.0
    volume_multiplier: PositiveFloat = 1.5
    supertrend_exit_multiplier: PositiveFloat = 0.98
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 18
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class HybridEmaMomentumTrendPersistence(Strategy):
    """Trade the source long-only EMA crossover and filtered exit signals.

    Managed runtime: one long position; the opening goes only through the shared
    capital-fraction decision with the Runtime exposure snapshot (the legacy fixed
    1-unit order maps to ``order_fraction``). The added ``stop_loss_pct`` loss exit
    (not in the source) is measured from the actual average fill on completed bars
    and latches (cancel orders, keep closing reduce-only) until flat with nothing
    pending; no entry on that path. A net long without a strategy position record
    is closed rather than held unprotected. Shutdown cancels orders and closes
    reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit, exit latch and reduce-only shutdown.
    """

    def __init__(self, config: HybridEmaMomentumTrendPersistenceConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("Fast EMA period must be lower than slow EMA period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            fast_ema_period=config.fast_ema_period,
            slow_ema_period=config.slow_ema_period,
            trend_ema_period=config.trend_ema_period,
            atr_period=config.atr_period,
            atr_ema_period=config.atr_ema_period,
            rsi_period=config.rsi_period,
            rsi_ema_period=config.rsi_ema_period,
            volume_ema_period=config.volume_ema_period,
            supertrend_factor=config.supertrend_factor,
            supertrend_atr_period=config.supertrend_atr_period,
            cooldown_minutes=config.cooldown_minutes,
            rsi_entry_offset=config.rsi_entry_offset,
            rsi_exit_offset=config.rsi_exit_offset,
            volume_multiplier=config.volume_multiplier,
            supertrend_exit_multiplier=config.supertrend_exit_multiplier,
        )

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry, exit_signal = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            self._latch_exit(is_long)
            return
        if self._has_pending():
            return
        if entry and not is_long:
            self._enter_long(bar.close.as_double())
        elif exit_signal and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            timestamp_ms=bar.ts_event // 1_000_000,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position or not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net long without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _enter_long(self, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.instrument = None
        self._exit_pending = False
        self._signals.reset()
