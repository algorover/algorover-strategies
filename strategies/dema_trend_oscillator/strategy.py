from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DemaTrendOscillatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dema_length: PositiveInt = 40
    base_length: PositiveInt = 20
    long_threshold: float = 55.0
    short_threshold: float = 45.0
    risk_reward_ratio: PositiveFloat = 1.5
    trail_atr_multiplier: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.1
    warmup_days: PositiveInt = 7


class DemaTrendOscillator(Strategy):
    """Trade delayed normalized-DEMA band breaks with a three-part exit.

    The FMZ source evaluates one-hour bars. A signal formed on the prior bar is
    acted on at the current bar, and accepted entries must alternate direction.
    Each entry freezes its current volatility-band stop and risk/reward target.
    The ATR trail activates after one trail distance of favorable movement and
    then follows the best observed bar extreme by the same distance.
    """

    def __init__(self, config: DemaTrendOscillatorConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 <= float(config.short_threshold) < float(config.long_threshold) <= 100.0:
            raise ValueError("thresholds must be ordered within [0, 100]")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_first = ExponentialMovingAverage(int(config.dema_length))
        self._ema_second = ExponentialMovingAverage(int(config.dema_length))
        self._atr = AverageTrueRange(14, ma_type=MovingAverageType.WILDER)
        self._dema_window: deque[float] = deque(maxlen=int(config.base_length))
        self._prior_long_condition = False
        self._prior_short_condition = False
        self._last_direction: str | None = None
        self._reverse_long: bool | None = None
        self._exit_pending = False
        self._entry_price = 0.0
        self._fixed_stop = 0.0
        self._take_profit = 0.0
        self._trail_distance = 0.0
        self._trail_stop: float | None = None
        self._best_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            high, low = bar.high.as_double(), bar.low.as_double()
            self._update_trail(high=high, low=low, long=is_long)
            if self._exit_pending or self._entry_price <= 0 or self._exit_hit(high=high, low=low, long=is_long):
                self._exit_pending = True
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if self._has_pending():
            return
        if self._exit_pending:
            self._exit_pending = False
            self._clear_exit()
            return
        if state is None:
            return
        if self._reverse_long is not None and not (is_long or is_short):
            long = self._reverse_long
            self._reverse_or_enter(OrderSide.BUY if long else OrderSide.SELL, state, long=long, close_existing=False)
        elif state["long"] and self._last_direction != "long":
            self._reverse_or_enter(OrderSide.BUY, state, long=True, close_existing=is_short)
        elif state["short"] and self._last_direction != "short":
            self._reverse_or_enter(OrderSide.SELL, state, long=False, close_existing=is_long)

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        self._ema_first.update_raw(close)
        if self._ema_first.initialized:
            self._ema_second.update_raw(float(self._ema_first.value))
        if not (self._atr.initialized and self._ema_first.initialized and self._ema_second.initialized):
            return None

        dema = 2.0 * float(self._ema_first.value) - float(self._ema_second.value)
        self._dema_window.append(dema)
        if len(self._dema_window) < int(self.config.base_length):
            return None

        base, deviation = self._mean_and_population_deviation(self._dema_window)
        upper = base + 2.0 * deviation
        lower = base - 2.0 * deviation
        width = upper - lower
        normalized = 50.0 if width == 0.0 else 100.0 * (dema - lower) / width
        long_signal = self._prior_long_condition
        short_signal = self._prior_short_condition
        self._prior_long_condition = normalized > float(self.config.long_threshold) and low > upper
        self._prior_short_condition = normalized < float(self.config.short_threshold) and high < lower
        return {
            "long": long_signal,
            "short": short_signal,
            "upper": upper,
            "lower": lower,
            "atr": float(self._atr.value),
            "high": high,
            "low": low,
            "close": close,
        }

    @staticmethod
    def _mean_and_population_deviation(values: deque[float]) -> tuple[float, float]:
        count = len(values)
        mean = sum(values) / count
        variance = sum((value - mean) ** 2 for value in values) / count
        return mean, sqrt(variance)

    @staticmethod
    def _entry_levels(
        close: float,
        band: float,
        atr: float,
        risk_reward_ratio: float,
        trail_atr_multiplier: float,
        *,
        long: bool,
    ) -> tuple[float, float, float]:
        risk = close - band if long else band - close
        target = close + risk * risk_reward_ratio if long else close - risk * risk_reward_ratio
        return band, target, atr * trail_atr_multiplier

    def _reverse_or_enter(
        self,
        side: OrderSide,
        state: dict[str, float | bool],
        *,
        long: bool,
        close_existing: bool,
    ) -> None:
        if close_existing:
            self._reverse_long = long
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        close = float(state["close"])
        band = float(state["upper"] if long else state["lower"])
        stop, target, trail = self._entry_levels(
            close,
            band,
            float(state["atr"]),
            float(self.config.risk_reward_ratio),
            float(self.config.trail_atr_multiplier),
            long=long,
        )
        if not (0 < stop < close < target if long else 0 < target < close < stop) or trail <= 0:
            return
        quantity = self._quantity(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._reverse_long = None
        self._last_direction = "long" if long else "short"
        self._entry_price = close
        self._fixed_stop = stop
        self._take_profit = target
        self._trail_distance = trail
        self._trail_stop = None
        self._best_price = close

    def _update_trail(self, *, high: float, low: float, long: bool) -> None:
        if self._entry_price <= 0.0 or self._trail_distance <= 0.0:
            return
        if long:
            self._best_price = max(self._best_price, high)
            if self._best_price >= self._entry_price + self._trail_distance:
                self._trail_stop = self._best_price - self._trail_distance
        else:
            self._best_price = min(self._best_price, low)
            if self._best_price <= self._entry_price - self._trail_distance:
                self._trail_stop = self._best_price + self._trail_distance

    def _exit_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._entry_price <= 0.0:
            return False
        if long:
            stop = max(self._fixed_stop, self._trail_stop or self._fixed_stop)
            return low <= stop or high >= self._take_profit
        stop = min(self._fixed_stop, self._trail_stop or self._fixed_stop)
        return high >= stop or low <= self._take_profit

    def _quantity(self, price: float):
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
                strategy_slug="dema-trend-oscillator", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-trend-oscillator", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_exit(self) -> None:
        self._entry_price = 0.0
        self._fixed_stop = 0.0
        self._take_profit = 0.0
        self._trail_distance = 0.0
        self._trail_stop = None
        self._best_price = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_first.reset()
        self._ema_second.reset()
        self._atr.reset()
        self._dema_window.clear()
        self._prior_long_condition = False
        self._prior_short_condition = False
        self._last_direction = None
        self._reverse_long = None
        self._exit_pending = False
        self._clear_exit()
