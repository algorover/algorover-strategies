from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-oscillator-trend-tracking-strategy"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


class _Ema:
    """Calculate a Pine-style EMA seeded by the first available value."""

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
    """Calculate Pine RMA with an SMA seed over the requested period."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque()
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _MomentumRsi:
    """Calculate RSI over the source momentum series used by the FMZ script."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._closes: deque[float] = deque(maxlen=period + 1)
        self._previous_momentum: float | None = None
        self._average_gain = _Rma(period)
        self._average_loss = _Rma(period)

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) <= self.period:
            return None
        momentum = close - self._closes[0]
        if self._previous_momentum is None:
            self._previous_momentum = momentum
            return None
        change = momentum - self._previous_momentum
        self._previous_momentum = momentum
        average_gain = self._average_gain.update(max(change, 0.0))
        average_loss = self._average_loss.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._closes.clear()
        self._previous_momentum = None
        self._average_gain.reset()
        self._average_loss.reset()


class _Atr:
    """Calculate Pine ATR as a Wilder RMA of true range."""

    def __init__(self, period: int) -> None:
        self._average = _Rma(period)
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        return self._average.update(true_range)

    def reset(self) -> None:
        self._average.reset()
        self._previous_close = None


class _Supertrend:
    """Reproduce `ta.supertrend`, including its signed direction convention."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self._atr = _Atr(atr_period)
        self.factor = factor
        self._previous_close: float | None = None
        self._upper_band: float | None = None
        self._lower_band: float | None = None
        self.value: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> tuple[float | None, int]:
        atr = self._atr.update(high, low, close)
        if atr is None:
            self._previous_close = close
            return self.value, self.direction

        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self.factor * atr
        basic_lower = midpoint - self.factor * atr
        previous_upper = self._upper_band
        previous_lower = self._lower_band
        previous_value = self.value

        if (
            previous_upper is None
            or basic_upper < previous_upper
            or self._previous_close is not None
            and self._previous_close > previous_upper
        ):
            self._upper_band = basic_upper
        else:
            self._upper_band = previous_upper
        if (
            previous_lower is None
            or basic_lower > previous_lower
            or self._previous_close is not None
            and self._previous_close < previous_lower
        ):
            self._lower_band = basic_lower
        else:
            self._lower_band = previous_lower

        if previous_value is None or previous_upper is None:
            self.direction = 1
        elif previous_value == previous_upper:
            self.direction = -1 if close > self._upper_band else 1
        else:
            self.direction = 1 if close < self._lower_band else -1
        self.value = self._lower_band if self.direction < 0 else self._upper_band
        self._previous_close = close
        return self.value, self.direction

    def reset(self) -> None:
        self._atr.reset()
        self._previous_close = None
        self._upper_band = None
        self._lower_band = None
        self.value = None
        self.direction = 1


class _EmaTrail:
    """Maintain the recursive percentage EMA trail from the source script."""

    def __init__(self, period: int, percent: float) -> None:
        self._ema = _Ema(period)
        self.fraction = percent / 100.0
        self.ema_value: float | None = None
        self.trail_value = 0.0
        self._previous_ema: float | None = None

    def update(self, close: float) -> tuple[float, float]:
        ema_value = self._ema.update(close)
        offset = ema_value * self.fraction
        previous_trail = self.trail_value
        fallback = ema_value - offset if ema_value > previous_trail else ema_value + offset
        if (
            ema_value < previous_trail
            and self._previous_ema is not None
            and self._previous_ema < previous_trail
        ):
            next_trail = min(previous_trail, ema_value + offset)
        elif (
            ema_value > previous_trail
            and self._previous_ema is not None
            and self._previous_ema > previous_trail
        ):
            next_trail = max(previous_trail, ema_value - offset)
        else:
            next_trail = fallback
        self._previous_ema = ema_value
        self.ema_value = ema_value
        self.trail_value = next_trail
        return ema_value, next_trail

    def reset(self) -> None:
        self._ema.reset()
        self.ema_value = None
        self.trail_value = 0.0
        self._previous_ema = None


@dataclass(frozen=True)
class _SignalSnapshot:
    """Return the closed-bar entry signals and stop state."""

    long_signal: bool
    short_signal: bool
    supertrend: float | None
    direction: int


class _SignalState:
    """Combine the source momentum, EMA trail, trend, and stage filters."""

    def __init__(
        self,
        momentum_rsi_period: int,
        momentum_rsi_threshold: float,
        atr_period: int,
        supertrend_factor: float,
        ema_trail_period: int,
        ema_trail_percent: float,
    ) -> None:
        self._momentum_rsi = _MomentumRsi(momentum_rsi_period)
        self._momentum_rsi_threshold = momentum_rsi_threshold
        self._supertrend = _Supertrend(atr_period, supertrend_factor)
        self._ema_trail = _EmaTrail(ema_trail_period, ema_trail_percent)
        self._ema50 = _Ema(50)
        self._ema150 = _Ema(150)
        self._ema200 = _Ema(200)

    def update(self, high: float, low: float, close: float) -> _SignalSnapshot:
        momentum_rsi = self._momentum_rsi.update(close)
        supertrend, direction = self._supertrend.update(high, low, close)
        trail_ema, trail = self._ema_trail.update(close)
        ema50 = self._ema50.update(close)
        ema150 = self._ema150.update(close)
        ema200 = self._ema200.update(close)

        buy_signal = (
            trail_ema > trail
            and direction < 0
            and momentum_rsi is not None
            and momentum_rsi > self._momentum_rsi_threshold
        )
        sell_signal = (
            trail_ema < trail
            and direction > 0
            and momentum_rsi is not None
            and momentum_rsi > self._momentum_rsi_threshold
        )
        long_stage = close > ema150 and ema50 > ema150 and ema150 > ema200
        short_stage = close < ema150 and ema50 < ema150 and ema150 < ema200
        return _SignalSnapshot(
            long_signal=buy_signal and long_stage and not short_stage,
            short_signal=sell_signal and short_stage and not long_stage,
            supertrend=supertrend,
            direction=direction,
        )

    def reset(self) -> None:
        self._momentum_rsi.reset()
        self._supertrend.reset()
        self._ema_trail.reset()
        self._ema50.reset()
        self._ema150.reset()
        self._ema200.reset()


def _static_exit_triggered(
    side: OrderSide,
    entry_price: float,
    high: float,
    low: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> bool:
    """Return whether a closed bar touched either static exit boundary."""
    stop_fraction = stop_loss_percent / 100.0
    target_fraction = take_profit_percent / 100.0
    if side == OrderSide.BUY:
        return low <= entry_price * (1.0 - stop_fraction) or high >= entry_price * (
            1.0 + target_fraction
        )
    return high >= entry_price * (1.0 + stop_fraction) or low <= entry_price * (
        1.0 - target_fraction
    )


class MomentumOscillatorTrendTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_rsi_period: PositiveInt = 10
    momentum_rsi_threshold: PositiveFloat = 60.0
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    ema_trail_period: PositiveInt = 12
    ema_trail_percent: PositiveFloat = 1.0
    trade_direction: str = "BOTH"
    dynamic_exit: bool = True
    static_exit: bool = False
    static_stop_loss_percent: PositiveFloat = 5.0
    static_take_profit_percent: PositiveFloat = 10.0
    warmup_days: PositiveInt = 210
    hard_stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class MomentumOscillatorTrendTrackingStrategy(Strategy):
    """Trade source-aligned stage trends with momentum and SuperTrend confirmation.

    Strategy Refactor V3: the legacy fixed ``trade_notional`` (50000 of a 100000
    starting balance) is replaced by the shared capital-fraction decision with the
    Runtime exposure snapshot (order_fraction 0.5 at leverage 1). Entries only from
    flat with nothing pending. Static levels are anchored on the actual average fill,
    and the added always-on ``hard_stop_loss_pct`` (the source static stop is disabled
    by default) or a position without a strategy position record cancels open orders
    and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: MomentumOscillatorTrendTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.trade_direction not in {"LONG", "SHORT", "BOTH"}:
            raise ValueError("trade_direction must be LONG, SHORT, or BOTH")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        for name in ("hard_stop_loss_pct", "static_stop_loss_percent"):
            if not STOP_LOSS_PCT_MIN <= float(getattr(config, name)) <= STOP_LOSS_PCT_MAX:
                raise ValueError(f"{name} must be within [0.1, 99.99]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            momentum_rsi_period=config.momentum_rsi_period,
            momentum_rsi_threshold=config.momentum_rsi_threshold,
            atr_period=config.atr_period,
            supertrend_factor=config.supertrend_factor,
            ema_trail_period=config.ema_trail_period,
            ema_trail_percent=config.ema_trail_percent,
        )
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snapshot = self._update(bar)
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if self._should_exit(bar, snapshot, is_long):
                self._latch_exit()
            return

        close = bar.close.as_double()
        if snapshot.long_signal and self.config.trade_direction in {"LONG", "BOTH"}:
            self._enter(OrderSide.BUY, close)
        elif snapshot.short_signal and self.config.trade_direction in {"SHORT", "BOTH"}:
            self._enter(OrderSide.SELL, close)

    def _update(self, bar: Bar) -> _SignalSnapshot:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _should_exit(
        self,
        bar: Bar,
        snapshot: _SignalSnapshot,
        is_long: bool,
    ) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # No recoverable entry (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        high = bar.high.as_double()
        low = bar.low.as_double()
        pct = float(self.config.hard_stop_loss_pct)
        if (low * 100.0 <= entry * (100.0 - pct)) if is_long else (
            high * 100.0 >= entry * (100.0 + pct)
        ):
            return True
        close = bar.close.as_double()
        dynamic_hit = (
            self.config.dynamic_exit
            and snapshot.supertrend is not None
            and (close < snapshot.supertrend if is_long else close > snapshot.supertrend)
        )
        static_hit = self.config.static_exit and _static_exit_triggered(
            side=OrderSide.BUY if is_long else OrderSide.SELL,
            entry_price=entry,
            high=high,
            low=low,
            stop_loss_percent=self.config.static_stop_loss_percent,
            take_profit_percent=self.config.static_take_profit_percent,
        )
        return bool(dynamic_hit or static_hit)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _enter(self, side: OrderSide, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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
        self._signals.reset()
        self._exit_pending = False
