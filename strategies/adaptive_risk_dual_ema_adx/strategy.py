from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineEma:
    """Calculate Pine's recursive EMA using its first-value seed."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Consume one value and return the current EMA."""
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class PineRma:
    """Calculate Pine's RMA with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the initialized RMA when available."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
        else:
            self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


@dataclass(frozen=True)
class DmiValue:
    """Hold the three values returned by Pine's DMI function."""

    plus_di: float
    minus_di: float
    adx: float


class PineDmi:
    """Calculate Pine-compatible DMI and ADX values."""

    def __init__(self, period: int = 14, adx_smoothing: int = 14) -> None:
        self.true_range = PineRma(period)
        self.plus_movement = PineRma(period)
        self.minus_movement = PineRma(period)
        self.adx = PineRma(adx_smoothing)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> DmiValue | None:
        """Consume one OHLC bar and return initialized DMI values."""
        if self.previous_close is None:
            true_range = high - low
            upward = 0.0
            downward = 0.0
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            upward = high - self.previous_high  # type: ignore[operator]
            downward = self.previous_low - low  # type: ignore[operator]
        plus = upward if upward > downward and upward > 0.0 else 0.0
        minus = downward if downward > upward and downward > 0.0 else 0.0
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close

        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus)
        smoothed_minus = self.minus_movement.update(minus)
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None
        plus_di = 0.0 if smoothed_range == 0.0 else 100.0 * smoothed_plus / smoothed_range
        minus_di = 0.0 if smoothed_range == 0.0 else 100.0 * smoothed_minus / smoothed_range
        directional_sum = plus_di + minus_di
        dx = 0.0 if directional_sum == 0.0 else 100.0 * abs(plus_di - minus_di) / directional_sum
        adx = self.adx.update(dx)
        return None if adx is None else DmiValue(plus_di, minus_di, adx)


@dataclass(frozen=True)
class SignalDecision:
    """Describe a completed-bar entry and its frozen bracket levels."""

    side: str | None
    stop_price: float | None
    target_price: float | None


class SignalEngine:
    """Evaluate the source indicators and entry conditions on completed bars."""

    def __init__(
        self,
        fast_ema_period: int,
        slow_ema_period: int,
        adx_threshold: float,
        swing_lookback: int,
        risk_reward: float,
    ) -> None:
        self.fast_ema = PineEma(fast_ema_period)
        self.slow_ema = PineEma(slow_ema_period)
        self.dmi = PineDmi(14, 14)
        self.atr = PineRma(14)
        self.adx_threshold = adx_threshold
        self.risk_reward = risk_reward
        self.highs: deque[float] = deque(maxlen=swing_lookback)
        self.lows: deque[float] = deque(maxlen=swing_lookback)
        self.previous_close: float | None = None
        self.previous_fast_ema: float | None = None
        self.previous_atr_close: float | None = None

    def update(self, high: float, low: float, close: float) -> SignalDecision:
        """Consume one completed bar and return any source entry decision."""
        fast_ema = self.fast_ema.update(close)
        slow_ema = self.slow_ema.update(close)
        dmi = self.dmi.update(high, low, close)
        true_range = high - low if self.previous_atr_close is None else max(
            high - low,
            abs(high - self.previous_atr_close),
            abs(low - self.previous_atr_close),
        )
        atr = self.atr.update(true_range)
        self.previous_atr_close = close
        self.highs.append(high)
        self.lows.append(low)

        crossed_above = (
            self.previous_close is not None
            and self.previous_fast_ema is not None
            and close > fast_ema
            and self.previous_close <= self.previous_fast_ema
        )
        crossed_below = (
            self.previous_close is not None
            and self.previous_fast_ema is not None
            and close < fast_ema
            and self.previous_close >= self.previous_fast_ema
        )
        self.previous_close = close
        self.previous_fast_ema = fast_ema
        if dmi is None or atr is None:
            return SignalDecision(None, None, None)

        uptrend = fast_ema > slow_ema and dmi.adx >= self.adx_threshold and dmi.plus_di > dmi.minus_di
        downtrend = fast_ema < slow_ema and dmi.adx >= self.adx_threshold and dmi.minus_di > dmi.plus_di
        if uptrend and crossed_above:
            stop = min(self.lows) - atr * 0.5
            return SignalDecision("LONG", stop, close + (close - stop) * self.risk_reward)
        if downtrend and crossed_below:
            stop = max(self.highs) + atr * 0.5
            return SignalDecision("SHORT", stop, close - (stop - close) * self.risk_reward)
        return SignalDecision(None, None, None)


class AdaptiveRiskDualEmaAdxStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 482489."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 50
    slow_ema_period: PositiveInt = 200
    adx_threshold: PositiveFloat = 25.0
    swing_lookback: PositiveInt = 5
    risk_reward: PositiveFloat = 1.5
    warmup_days: PositiveInt = 1
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class AdaptiveRiskDualEmaAdxStrategy(Strategy):
    """Dual-EMA and DMI trend strategy with fixed ATR swing brackets."""

    def __init__(self, config: AdaptiveRiskDualEmaAdxStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 3 * 60:
            raise ValueError("bar_type must use the source 3-minute timeframe")
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.risk_reward < 1.0:
            raise ValueError("risk_reward must be at least one")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self.pending_reversal: SignalDecision | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Build a fresh source-compatible signal engine."""
        return SignalEngine(
            fast_ema_period=self.config.fast_ema_period,
            slow_ema_period=self.config.slow_ema_period,
            adx_threshold=self.config.adx_threshold,
            swing_lookback=self.config.swing_lookback,
            risk_reward=self.config.risk_reward,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        decision = self._update_signal(bar)
        if decision.side is None:
            return
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        position = positions[0] if positions else None
        if position is None:
            if not self._has_entry_in_flight():
                self._submit_bracket(decision)
            return

        position_side = "LONG" if position.is_long else "SHORT"
        if position_side == decision.side:
            self._update_bracket(decision)
            return
        self.pending_reversal = decision
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Submit a stored opposite entry after the previous position closes."""
        if self.pending_reversal is None or self.instrument is None:
            return
        decision = self.pending_reversal
        self.pending_reversal = None
        self._submit_bracket(decision)

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update indicators and return the source conditions for one bar."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_entry_in_flight(self) -> bool:
        """Return whether this strategy already owns an active entry order."""
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        orders += self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return any("ENTRY" in (order.tags or []) for order in orders)

    def _submit_bracket(self, decision: SignalDecision) -> None:
        """Submit one market entry with the source stop and profit target."""
        assert self.instrument is not None
        assert decision.side is not None and decision.stop_price is not None and decision.target_price is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self, decision.stop_price
            )
            sizing = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=(
                    float(self.config.max_equivalent_leverage)
                    if self.config.max_equivalent_leverage is not None else None
                ),
                price=decision.stop_price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=sizing.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=decision.stop_price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
            stop_price = self.instrument.make_price(decision.stop_price)
            target_price = self.instrument.make_price(decision.target_price)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive_risk_dual_ema_adx", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="adaptive_risk_dual_ema_adx",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": sizing.target_notional,
                     "current_gross_exposure": sizing.current_gross_exposure,
                     "reserved_open_order_exposure": sizing.reserved_open_order_exposure,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if decision.side == "LONG" else OrderSide.SELL,
            quantity=quantity,
            sl_trigger_price=stop_price,
            tp_price=target_price,
            tp_post_only=False,
        )

    def _update_bracket(self, decision: SignalDecision) -> None:
        """Move existing exits when Pine reissues the same strategy.exit call."""
        assert self.instrument is not None
        assert decision.stop_price is not None and decision.target_price is not None
        stop_price = self.instrument.make_price(decision.stop_price)
        target_price = self.instrument.make_price(decision.target_price)
        for order in self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            if "STOP_LOSS" in (order.tags or []):
                if order.trigger_price != stop_price:
                    self.modify_order(order, trigger_price=stop_price)
            elif "TAKE_PROFIT" in (order.tags or []):
                if order.price != target_price:
                    self.modify_order(order, price=target_price)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self.pending_reversal = None
