from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


class PineEma:
    """Calculate an EMA after seeding it with a simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("EMA period must be positive")
        self.period = period
        self.reset()

    def reset(self) -> None:
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class PineRsi:
    """Calculate Wilder RSI with the source-compatible initial average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("RSI period must be positive")
        self.period = period
        self.reset()

    def reset(self) -> None:
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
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
            self._average_gain = (
                self._average_gain * (self.period - 1) + gain
            ) / self.period
            self._average_loss = (
                self._average_loss * (self.period - 1) + loss
            ) / self.period
        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + strength)


class WilderAtr:
    """Calculate true range and its Wilder moving average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        self.period = period
        self.reset()

    def reset(self) -> None:
        self._previous_close: float | None = None
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
        else:
            self.value = (
                self.value * (self.period - 1) + true_range
            ) / self.period
        return self.value


class QqeTrail:
    """Produce the first QQE trailing line used by the Bollinger test."""

    def __init__(self, rsi_period: int, smoothing: int, factor: float) -> None:
        self._rsi = PineRsi(rsi_period)
        self._rsi_ema = PineEma(smoothing)
        wilders_period = rsi_period * 2 - 1
        self._atr_ema = PineEma(wilders_period)
        self._dar_ema = PineEma(wilders_period)
        self.factor = factor
        self._previous_rsi: float | None = None
        self._long_band: float | None = None
        self._short_band: float | None = None
        self._previous_long_band: float | None = None
        self._previous_short_band: float | None = None
        self._trend = 1

    @staticmethod
    def _cross(a: float, previous_a: float, b: float, previous_b: float) -> bool:
        return (a > b and previous_a <= previous_b) or (
            a < b and previous_a >= previous_b
        )

    def update(self, close: float) -> tuple[float, float] | None:
        rsi = self._rsi.update(close)
        if rsi is None:
            return None
        smoothed_rsi = self._rsi_ema.update(rsi)
        if smoothed_rsi is None:
            return None
        if self._previous_rsi is None:
            self._previous_rsi = smoothed_rsi
            return None
        atr_rsi = abs(smoothed_rsi - self._previous_rsi)
        smoothed_atr = self._atr_ema.update(atr_rsi)
        if smoothed_atr is None:
            self._previous_rsi = smoothed_rsi
            return None
        dar_value = self._dar_ema.update(smoothed_atr)
        if dar_value is None:
            self._previous_rsi = smoothed_rsi
            return None

        dar = dar_value * self.factor
        new_long = smoothed_rsi - dar
        new_short = smoothed_rsi + dar
        long_band = new_long
        short_band = new_short
        if (
            self._long_band is not None
            and self._previous_rsi > self._long_band
            and smoothed_rsi > self._long_band
        ):
            long_band = max(self._long_band, new_long)
        if (
            self._short_band is not None
            and self._previous_rsi < self._short_band
            and smoothed_rsi < self._short_band
        ):
            short_band = min(self._short_band, new_short)

        if (
            self._short_band is not None
            and self._previous_short_band is not None
            and self._cross(
                smoothed_rsi,
                self._previous_rsi,
                self._short_band,
                self._previous_short_band,
            )
        ):
            self._trend = 1
        elif (
            self._long_band is not None
            and self._previous_long_band is not None
            and self._cross(
                self._long_band,
                self._previous_long_band,
                smoothed_rsi,
                self._previous_rsi,
            )
        ):
            self._trend = -1

        trail = long_band if self._trend == 1 else short_band
        self._previous_long_band = self._long_band
        self._previous_short_band = self._short_band
        self._long_band = long_band
        self._short_band = short_band
        self._previous_rsi = smoothed_rsi
        return smoothed_rsi, trail


class SmoothedRsi:
    """Calculate the second QQE RSI path used for its threshold color."""

    def __init__(self, period: int, smoothing: int) -> None:
        self._rsi = PineRsi(period)
        self._ema = PineEma(smoothing)

    def update(self, close: float) -> float | None:
        value = self._rsi.update(close)
        return None if value is None else self._ema.update(value)


@dataclass(frozen=True)
class SignalDecision:
    """Describe source entry and color-transition exit signals for one bar."""

    open_long: bool = False
    open_short: bool = False
    close_long: bool = False
    close_short: bool = False


class SolidTrendSignal:
    """Combine the SSL baseline, QQE MOD, and WAE source conditions."""

    def __init__(
        self,
        *,
        baseline_length: int,
        rsi_period: int,
        rsi_smoothing: int,
        qqe_factor: float,
        bollinger_length: int,
        bollinger_multiplier: float,
        rsi2_period: int,
        rsi2_smoothing: int,
        qqe_threshold: float,
        wae_sensitivity: float,
        wae_fast_length: int,
        wae_slow_length: int,
    ) -> None:
        self._baseline = PineEma(baseline_length)
        self._qqe = QqeTrail(rsi_period, rsi_smoothing, qqe_factor)
        self._rsi2 = SmoothedRsi(rsi2_period, rsi2_smoothing)
        self._trail_window: deque[float] = deque(maxlen=bollinger_length)
        self._bollinger_length = bollinger_length
        self._bollinger_multiplier = bollinger_multiplier
        self._qqe_threshold = qqe_threshold
        self._fast_ema = PineEma(wae_fast_length)
        self._slow_ema = PineEma(wae_slow_length)
        self._wae_sensitivity = wae_sensitivity
        self._previous_macd: float | None = None
        self._previous_green1 = False
        self._previous_green2 = False
        self._previous_red1 = False
        self._previous_red2 = False

    def update(self, close: float) -> SignalDecision:
        baseline = self._baseline.update(close)
        qqe = self._qqe.update(close)
        rsi2 = self._rsi2.update(close)
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)
        macd_delta: float | None = None
        if fast is not None and slow is not None:
            macd = fast - slow
            if self._previous_macd is not None:
                macd_delta = (macd - self._previous_macd) * self._wae_sensitivity
            self._previous_macd = macd
        if baseline is None or qqe is None or rsi2 is None or macd_delta is None:
            return SignalDecision()

        rsi1, trail = qqe
        self._trail_window.append(trail - 50.0)
        if len(self._trail_window) < self._bollinger_length:
            return SignalDecision()
        mean = sum(self._trail_window) / self._bollinger_length
        variance = sum((value - mean) ** 2 for value in self._trail_window)
        deviation = sqrt(variance / self._bollinger_length)
        upper = mean + self._bollinger_multiplier * deviation
        lower = mean - self._bollinger_multiplier * deviation
        green1 = rsi2 - 50.0 > self._qqe_threshold
        green2 = rsi1 - 50.0 > upper
        red1 = rsi2 - 50.0 < -self._qqe_threshold
        red2 = rsi1 - 50.0 < lower
        long_transition = (
            not self._previous_green1 or not self._previous_green2
        ) and green1 and green2
        short_transition = (
            not self._previous_red1 or not self._previous_red2
        ) and red1 and red2
        self._previous_green1 = green1
        self._previous_green2 = green2
        self._previous_red1 = red1
        self._previous_red2 = red2
        return SignalDecision(
            open_long=close > baseline and long_transition and macd_delta > 0.0,
            open_short=close < baseline and short_transition and macd_delta < 0.0,
            close_long=short_transition,
            close_short=long_transition,
        )


STRATEGY_SLUG = "solid-trend-following"


def risk_fraction(risk_percent: float, entry: float, stop: float) -> float:
    """Return the source position fraction capped at full account equity."""
    expected_risk = abs(entry - stop) / entry
    if expected_risk <= 0.0:
        return 1.0
    return min(1.0, (risk_percent / 100.0) / expected_risk)


class SolidTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 440092."""

    instrument_id: InstrumentId
    bar_type: BarType
    baseline_length: PositiveInt = 30
    baseline_channel_multiplier: PositiveFloat = 0.2
    rsi_period: PositiveInt = 6
    rsi_smoothing: PositiveInt = 5
    qqe_factor: PositiveFloat = 3.0
    qqe_threshold: PositiveFloat = 3.0
    qqe_bollinger_length: PositiveInt = 50
    qqe_bollinger_multiplier: PositiveFloat = 0.35
    rsi2_period: PositiveInt = 6
    rsi2_smoothing: PositiveInt = 5
    qqe2_factor: PositiveFloat = 1.61
    wae_sensitivity: PositiveFloat = 150.0
    wae_fast_length: PositiveInt = 20
    wae_slow_length: PositiveInt = 40
    wae_channel_length: PositiveInt = 20
    wae_stdev_multiplier: PositiveFloat = 2.0
    stop_atr_period: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 3.0
    reward_ratio: PositiveFloat = 1.5
    take_profit_percent: PositiveFloat = 50.0
    risk_per_trade_percent: PositiveFloat = 3.0
    warmup_days: PositiveInt = 7
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SolidTrendFollowingStrategy(Strategy):
    """Bidirectional one-hour trend strategy with ATR risk exits.

    Managed runtime (Strategy Refactor V3): the source risk sizing
    ``min(1, risk% / stop distance%)`` of ``capital_base`` becomes a bounded
    ``strategy_size_multiplier`` on ``order_fraction`` of ``initial_capital x leverage``
    through the shared capital-fraction decision with the Runtime exposure snapshot.
    An opposite entry closes the open position reduce-only first (instead of one
    netting order adding the old quantity) and opens only after ``on_position_closed``
    proves the account flat with nothing pending. The source ATR stop latches
    reduce-only closes until flat; a position without stop state (restart) is closed.
    """

    def __init__(self, config: SolidTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.take_profit_percent > 100.0:
            raise ValueError("take_profit_percent must be <= 100")
        if config.stop_atr_multiplier < 0.1:
            raise ValueError("stop_atr_multiplier must be at least 0.1")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self._size_multiplier = 1.0
        self.instrument: Instrument | None = None
        self.signal = self._new_signal()
        self.atr = WilderAtr(self.config.stop_atr_period)
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._partial_taken = False

    def _new_signal(self) -> SolidTrendSignal:
        return SolidTrendSignal(
            baseline_length=self.config.baseline_length,
            rsi_period=self.config.rsi_period,
            rsi_smoothing=self.config.rsi_smoothing,
            qqe_factor=float(self.config.qqe_factor),
            bollinger_length=self.config.qqe_bollinger_length,
            bollinger_multiplier=float(self.config.qqe_bollinger_multiplier),
            rsi2_period=self.config.rsi2_period,
            rsi2_smoothing=self.config.rsi2_smoothing,
            qqe_threshold=float(self.config.qqe_threshold),
            wae_sensitivity=float(self.config.wae_sensitivity),
            wae_fast_length=self.config.wae_fast_length,
            wae_slow_length=self.config.wae_slow_length,
        )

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
        atr = self.atr.update(high, low, close)
        decision = self.signal.update(close)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = in_position and self._stop_price is None and not self._has_pending()
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._apply_risk_exit(high, low):
            return
        if atr is not None and decision.open_long and not is_long:
            self._reverse_or_open(OrderSide.BUY, close, atr, in_position)
            return
        if atr is not None and decision.open_short and not is_short:
            self._reverse_or_open(OrderSide.SELL, close, atr, in_position)
            return
        if decision.close_long and self.portfolio.is_net_long(self.config.instrument_id):
            self._close_position()
        elif decision.close_short and self.portfolio.is_net_short(
            self.config.instrument_id
        ):
            self._close_position()

    def _apply_risk_exit(self, high: float, low: float) -> bool:
        if self._stop_price is None or self._take_profit_price is None:
            return False
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = (is_long and low <= self._stop_price) or (
            is_short and high >= self._stop_price
        )
        if stop_hit:
            self._latch_exit(True)
            return True
        take_profit_hit = (is_long and high >= self._take_profit_price) or (
            is_short and low <= self._take_profit_price
        )
        if take_profit_hit and not self._partial_taken:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if positions:
                fraction = float(self.config.take_profit_percent) / 100.0
                raw_quantity = positions[0].quantity.as_double() * fraction
                side = OrderSide.SELL if is_long else OrderSide.BUY
                self._submit_market(side, raw_quantity, reduce_only=True)
                self._partial_taken = True
        return False

    def _reverse_or_open(
        self, side: OrderSide, close: float, atr: float, in_position: bool,
    ) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._close_position()
            self._deferred_entry = (side, close, atr)
            return
        self._open(side, close, atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, close, atr)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._close_position()
        if in_position:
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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, close: float, atr: float) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        distance = float(self.config.stop_atr_multiplier) * atr
        stop = close - distance if side == OrderSide.BUY else close + distance
        # Source risk sizing bounded to at most the full order budget.
        self._size_multiplier = risk_fraction(
            float(self.config.risk_per_trade_percent),
            close,
            stop,
        )
        try:
            quantity = self._qty(close)
        finally:
            self._size_multiplier = 1.0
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
        reward = float(self.config.reward_ratio) * distance
        self._take_profit_price = (
            close + reward if side == OrderSide.BUY else close - reward
        )
        self._partial_taken = False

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
                strategy_size_multiplier=float(getattr(self, "_size_multiplier", 1.0)),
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

    def _submit_market(
        self,
        side: OrderSide,
        raw_quantity: float,
        *,
        reduce_only: bool = False,
    ) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Order quantity violates instrument precision")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=reduce_only,
        )
        self.submit_order(order)

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = None
        self._take_profit_price = None
        self._partial_taken = False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self.atr = WilderAtr(self.config.stop_atr_period)
        self._stop_price = None
        self._take_profit_price = None
        self._partial_taken = False
        self._exit_pending = False
        self._deferred_entry = None
        self._size_multiplier = 1.0
