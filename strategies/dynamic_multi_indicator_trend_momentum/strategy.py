from __future__ import annotations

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


Signal = Literal[-1, 0, 1]

STRATEGY_SLUG = "dynamic-multi-indicator-trend-momentum"


class PineEma:
    """Calculate a Pine-compatible EMA seeded by the first value."""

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


class PineRma:
    """Calculate Pine RMA with an SMA seed followed by Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + value) / self.period

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class PineRsi:
    """Calculate RSI using the two Pine RMA components."""

    def __init__(self, period: int) -> None:
        self.gains = PineRma(period)
        self.losses = PineRma(period)
        self.value: float | None = None
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self.gains.update(max(change, 0.0))
        self.losses.update(max(-change, 0.0))
        if self.gains.value is not None and self.losses.value is not None:
            if self.losses.value == 0.0:
                self.value = 100.0 if self.gains.value > 0.0 else 50.0
            else:
                relative_strength = self.gains.value / self.losses.value
                self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        self._previous_close = close

    def reset(self) -> None:
        self.gains.reset()
        self.losses.reset()
        self.value = None
        self._previous_close = None


class PineAtr:
    """Calculate true range and Pine ATR using Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.average = PineRma(period)
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.average.initialized

    @property
    def value(self) -> float | None:
        return self.average.value

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self.average.update(true_range)
        self._previous_close = close

    def reset(self) -> None:
        self.average.reset()
        self._previous_close = None


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return Pine crossover semantics for two fully initialized series."""
    return left > right and previous_left <= previous_right


def trend_momentum_signal(
    *,
    previous_fast_ema: float,
    previous_slow_ema: float,
    fast_ema: float,
    slow_ema: float,
    close: float,
    trend_ema: float,
    rsi: float,
    macd: float,
    macd_signal: float,
) -> Signal:
    """Return 1 for the source buy marker, -1 for its sell marker, or 0."""
    if (
        crossover(previous_fast_ema, previous_slow_ema, fast_ema, slow_ema)
        and rsi > 55.0
        and macd > macd_signal
        and close > trend_ema
    ):
        return 1
    if (
        crossover(previous_slow_ema, previous_fast_ema, slow_ema, fast_ema)
        and rsi < 45.0
        and macd < macd_signal
        and close < trend_ema
    ):
        return -1
    return 0


def long_exit_levels(close: float, atr: float, atr_multiplier: float, risk_reward_ratio: float) -> tuple[float, float]:
    """Return the source stop and take-profit prices as a two-item tuple."""
    stop_loss = close - atr * atr_multiplier
    take_profit = close + (close - stop_loss) * risk_reward_ratio
    return stop_loss, take_profit


class DynamicMultiIndicatorTrendMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 489041."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 50
    ema_trend_length: PositiveInt = 200
    atr_length: PositiveInt = 14
    risk_reward_ratio: PositiveFloat = 2.0
    atr_multiplier: PositiveFloat = 1.5
    rsi_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    warmup_days: PositiveInt = 9
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class DynamicMultiIndicatorTrendMomentumStrategy(Strategy):
    """Run the source long-only trend and momentum strategy on confirmed bars.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the fixed 1 BTC ``quantity`` is replaced
    by ``order_fraction``). The source ATR stop and reward target are checked on
    completed bars; a breach (or a long position without known exit levels)
    cancels open orders and closes reduce-only through a persistent latch until
    actually flat with nothing pending. No entry is evaluated on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DynamicMultiIndicatorTrendMomentumConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.fast_ema = PineEma(config.ema_fast_length)
        self.slow_ema = PineEma(config.ema_slow_length)
        self.trend_ema = PineEma(config.ema_trend_length)
        self.rsi = PineRsi(config.rsi_length)
        self.macd_fast_ema = PineEma(config.macd_fast_length)
        self.macd_slow_ema = PineEma(config.macd_slow_length)
        self.macd_signal_ema = PineEma(config.macd_signal_length)
        self.atr = PineAtr(config.atr_length)
        self._previous_fast_ema: float | None = None
        self._previous_slow_ema: float | None = None
        self._stop_loss: float | None = None
        self._take_profit: float | None = None
        self._exit_pending = False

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
        previous_fast = self.fast_ema.value
        previous_slow = self.slow_ema.value

        self.fast_ema.update(close)
        self.slow_ema.update(close)
        self.trend_ema.update(close)
        self.rsi.update(close)
        self.macd_fast_ema.update(close)
        self.macd_slow_ema.update(close)
        assert self.macd_fast_ema.value is not None
        assert self.macd_slow_ema.value is not None
        macd = self.macd_fast_ema.value - self.macd_slow_ema.value
        self.macd_signal_ema.update(macd)
        self.atr.update(high, low, close)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exiting = False
        if allow_orders and (self._exit_pending or (is_long and self._exit_hit(high, low))):
            exiting = self._latch_exit(is_long)
            is_long = False
        if (
            allow_orders
            and not exiting
            and not is_long
            and not self._has_pending()
            and self._indicators_ready()
        ):
            assert previous_fast is not None
            assert previous_slow is not None
            assert self.fast_ema.value is not None
            assert self.slow_ema.value is not None
            assert self.trend_ema.value is not None
            assert self.rsi.value is not None
            assert self.macd_signal_ema.value is not None
            signal = trend_momentum_signal(
                previous_fast_ema=previous_fast,
                previous_slow_ema=previous_slow,
                fast_ema=self.fast_ema.value,
                slow_ema=self.slow_ema.value,
                close=close,
                trend_ema=self.trend_ema.value,
                rsi=self.rsi.value,
                macd=macd,
                macd_signal=self.macd_signal_ema.value,
            )
            # The source calculates a sell marker but submits entries only for buys.
            if signal == 1:
                assert self.atr.value is not None
                self._stop_loss, self._take_profit = long_exit_levels(
                    close,
                    self.atr.value,
                    self.config.atr_multiplier,
                    self.config.risk_reward_ratio,
                )
                self._submit_long_entry(close)

        self._previous_fast_ema = self.fast_ema.value
        self._previous_slow_ema = self.slow_ema.value

    def _indicators_ready(self) -> bool:
        return all(
            value is not None
            for value in (
                self._previous_fast_ema,
                self._previous_slow_ema,
                self.fast_ema.value,
                self.slow_ema.value,
                self.trend_ema.value,
                self.rsi.value,
                self.macd_signal_ema.value,
                self.atr.value,
            )
        )

    def _exit_hit(self, high: float, low: float) -> bool:
        """Source ATR stop / reward target; a long without known levels exits too."""
        if self._stop_loss is None or self._take_profit is None:
            return True
        return low <= self._stop_loss or high >= self._take_profit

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
        self._stop_loss = None
        self._take_profit = None
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_long_entry(self, price: float) -> None:
        """Submit one source long entry through managed sizing."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def on_reset(self) -> None:
        for indicator in (
            self.fast_ema,
            self.slow_ema,
            self.trend_ema,
            self.rsi,
            self.macd_fast_ema,
            self.macd_slow_ema,
            self.macd_signal_ema,
            self.atr,
        ):
            indicator.reset()
        self._previous_fast_ema = None
        self._previous_slow_ema = None
        self._stop_loss = None
        self._take_profit = None
        self._exit_pending = False
