from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderAverage:
    """Calculate Pine-compatible RMA values from a completed-bar stream."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one finite value and return the current RMA when initialized."""
        if not isfinite(value):
            raise ValueError("RMA input must be finite")
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value

    def reset(self) -> None:
        """Clear the seed and initialized value."""
        self._seed.clear()
        self.value = None


@dataclass(frozen=True)
class TrendSignal:
    """Return the completed-bar indicator state and directional crossover flags."""

    ema: float
    atr: float
    adx: float
    enter_long: bool
    enter_short: bool


class EmaAdxSignalState:
    """Reproduce the source EMA, ATR, manual ADX, and crossover calculations."""

    def __init__(self, ema_length: int, adx_length: int, atr_length: int, adx_threshold: float) -> None:
        if ema_length <= 0 or adx_length <= 0 or atr_length <= 0:
            raise ValueError("indicator lengths must be positive")
        if not isfinite(adx_threshold) or adx_threshold < 0.0:
            raise ValueError("adx_threshold must be finite and non-negative")
        self.ema_length = ema_length
        self.adx_threshold = adx_threshold
        self._ema_alpha = 2.0 / (ema_length + 1.0)
        self._ema_seed: list[float] = []
        self._ema: float | None = None
        self._atr = WilderAverage(atr_length)
        self._plus_dm = WilderAverage(adx_length)
        self._minus_dm = WilderAverage(adx_length)
        self._directional_tr = WilderAverage(adx_length)
        self._adx = WilderAverage(adx_length)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._previous_ema: float | None = None

    def update(self, high: float, low: float, close: float) -> TrendSignal | None:
        """Consume one completed OHLC bar and return a signal after all indicators initialize."""
        if not all(isfinite(value) and value > 0.0 for value in (high, low, close)):
            raise ValueError("bar prices must be finite and positive")
        if high < low:
            raise ValueError("high must be greater than or equal to low")

        previous_close = self._previous_close if self._previous_close is not None else close
        previous_high = self._previous_high if self._previous_high is not None else high
        previous_low = self._previous_low if self._previous_low is not None else low
        true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        up_move = max(high - previous_high, 0.0)
        down_move = max(previous_low - low, 0.0)
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0

        atr = self._atr.update(true_range)
        smooth_plus = self._plus_dm.update(plus_dm)
        smooth_minus = self._minus_dm.update(minus_dm)
        smooth_tr = self._directional_tr.update(true_range)
        adx: float | None = None
        if smooth_plus is not None and smooth_minus is not None and smooth_tr is not None:
            if smooth_tr == 0.0:
                dx = 0.0
            else:
                plus_di = 100.0 * smooth_plus / smooth_tr
                minus_di = 100.0 * smooth_minus / smooth_tr
                total_di = plus_di + minus_di
                dx = 0.0 if total_di == 0.0 else 100.0 * abs(plus_di - minus_di) / total_di
            adx = self._adx.update(dx)

        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == self.ema_length:
                self._ema = sum(self._ema_seed) / self.ema_length
                self._ema_seed.clear()
        else:
            self._ema += self._ema_alpha * (close - self._ema)

        enter_long = False
        enter_short = False
        if self._ema is not None and self._previous_ema is not None and self._previous_close is not None and adx is not None:
            trending = adx > self.adx_threshold
            enter_long = trending and self._previous_close <= self._previous_ema and close > self._ema
            enter_short = trending and self._previous_close >= self._previous_ema and close < self._ema

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        if self._ema is not None:
            self._previous_ema = self._ema
        if self._ema is None or atr is None or adx is None:
            return None
        return TrendSignal(self._ema, atr, adx, enter_long, enter_short)

    def reset(self) -> None:
        """Clear every rolling indicator and crossover value."""
        self._ema_seed.clear()
        self._ema = None
        self._atr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._directional_tr.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._previous_ema = None


@dataclass
class ExitPlan:
    """Track source exit levels and the remaining entry fractions for one position."""

    side: OrderSide
    stop: float
    tp1: float
    tp2: float
    trail_distance: float
    trail_activation: float
    tp1_open: bool = True
    tp2_open: bool = True
    trail_open: bool = True
    trail_active: bool = False
    favorable_extreme: float | None = None

    def evaluate(self, high: float, low: float) -> tuple[float, bool]:
        """Return the newly reached fixed-profit fraction and whether all remainder must close."""
        if self.side == OrderSide.BUY:
            if low <= self.stop:
                return 0.0, True
            fixed_fraction = 0.0
            if self.tp1_open and high >= self.tp1:
                self.tp1_open = False
                fixed_fraction += 0.30
            if self.tp2_open and high >= self.tp2:
                self.tp2_open = False
                fixed_fraction += 0.50
            if self.trail_open and high >= self.trail_activation:
                self.trail_active = True
            if self.trail_active:
                self.favorable_extreme = high if self.favorable_extreme is None else max(self.favorable_extreme, high)
                if low <= self.favorable_extreme - self.trail_distance:
                    self.trail_open = False
                    return fixed_fraction, True
            return fixed_fraction, False

        if high >= self.stop:
            return 0.0, True
        fixed_fraction = 0.0
        if self.tp1_open and low <= self.tp1:
            self.tp1_open = False
            fixed_fraction += 0.30
        if self.tp2_open and low <= self.tp2:
            self.tp2_open = False
            fixed_fraction += 0.50
        if self.trail_open and low <= self.trail_activation:
            self.trail_active = True
        if self.trail_active:
            self.favorable_extreme = low if self.favorable_extreme is None else min(self.favorable_extreme, low)
            if high >= self.favorable_extreme + self.trail_distance:
                self.trail_open = False
                return fixed_fraction, True
        return fixed_fraction, False


class DynamicTrendEmaAdxMultiLevelTakeProfitConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ EMA-ADX multi-level exit migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    adx_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    adx_threshold: float = 20.0
    risk_reward: PositiveFloat = 2.0
    tp1_ratio: PositiveFloat = 1.0
    tp2_ratio: PositiveFloat = 2.0
    trail_atr: PositiveFloat = 3.0
    notional_fraction: PositiveFloat = 2.5
    warmup_days: PositiveInt = 10


class DynamicTrendEmaAdxMultiLevelTakeProfit(Strategy):
    """Trade EMA crossovers filtered by ADX with ATR-based multi-level exits."""

    def __init__(self, config: DynamicTrendEmaAdxMultiLevelTakeProfitConfig) -> None:
        super().__init__(config)
        for name in ("adx_threshold", "risk_reward", "tp1_ratio", "tp2_ratio", "trail_atr", "notional_fraction"):
            value = float(getattr(config, name))
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if config.tp2_ratio <= config.tp1_ratio:
            raise ValueError("tp2_ratio must be greater than tp1_ratio")
        required_bars = max(config.ema_length, config.atr_length, config.adx_length * 2 - 1)
        required = config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.signal_state = EmaAdxSignalState(
            config.ema_length,
            config.adx_length,
            config.atr_length,
            config.adx_threshold,
        )
        self.exit_plan: ExitPlan | None = None
        self._entry_quantity: float | None = None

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
            self.signal_state.update(data.high.as_double(), data.low.as_double(), data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if not is_long and not is_short:
            self.exit_plan = None
            self._entry_quantity = None
        elif self.exit_plan is not None:
            fixed_fraction, close_remainder = self.exit_plan.evaluate(high, low)
            if close_remainder:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self.exit_plan = None
                self.signal_state.update(high, low, close)
                return
            if fixed_fraction > 0.0 and not self._has_pending_orders():
                self._submit_reduction(fixed_fraction, is_long)

        signal = self.signal_state.update(high, low, close)
        if signal is None or self._has_pending_orders():
            return
        if not is_long and not is_short:
            if signal.enter_long:
                self._submit_entry(OrderSide.BUY, close, low, high, signal.atr)
            elif signal.enter_short:
                self._submit_entry(OrderSide.SELL, close, low, high, signal.atr)
        elif is_long and signal.enter_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.exit_plan = None
        elif is_short and signal.enter_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.exit_plan = None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, close: float, low: float, high: float, atr: float) -> None:
        quantity = self._position_quantity(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_quantity = quantity.as_double()
        if side == OrderSide.BUY:
            stop = low - atr
            tp1 = close + float(self.config.tp1_ratio) * atr
            tp2 = close + float(self.config.tp2_ratio) * atr
        else:
            stop = high + atr
            tp1 = close - float(self.config.tp1_ratio) * atr
            tp2 = close - float(self.config.tp2_ratio) * atr
        trail_distance = float(self.config.trail_atr) * atr
        trail_activation = close + trail_distance if side == OrderSide.BUY else close - trail_distance
        self.exit_plan = ExitPlan(side, stop, tp1, tp2, trail_distance, trail_activation)

    def _submit_reduction(self, fraction: float, is_long: bool) -> None:
        if self.instrument is None or self._entry_quantity is None:
            return
        try:
            quantity = self.instrument.make_qty(self._entry_quantity * fraction, round_down=True)
        except ValueError:
            self.log.warning("Partial exit quantity is below the instrument minimum")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if is_long else OrderSide.BUY,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        currency = self.instrument.settlement_currency
        balance = account.balance_free(currency) or account.balance_total(currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {currency}")
            return None
        raw_quantity = balance.as_double() * float(self.config.notional_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_quantity}")
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.signal_state.reset()
        self.exit_plan = None
        self._entry_quantity = None

    def on_reset(self) -> None:
        self.signal_state.reset()
        self.exit_plan = None
        self._entry_quantity = None
