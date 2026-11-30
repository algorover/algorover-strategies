from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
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


def _crossed_over(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    """Return whether series A crossed strictly above series B."""
    return previous_a <= previous_b and a > b


def _crossed_under(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    """Return whether series A crossed strictly below series B."""
    return previous_a >= previous_b and a < b


def _bounce_signals(
    smma: float,
    ema: float,
    sma: float,
    low_five_bars_ago: float,
    low_two_bars_ago: float,
    high_five_bars_ago: float,
    high_two_bars_ago: float,
    previous_close: float,
    offset_ema: float,
    force_ema_trend: bool,
) -> tuple[bool, bool]:
    """Return the Pine bull and bear bounce conditions in source order."""
    bull = (
        smma > ema
        and ema > sma
        and low_five_bars_ago > ema
        and low_two_bars_ago < ema
        and previous_close > ema
        and (offset_ema > sma or not force_ema_trend)
    )
    bear = (
        smma < ema
        and ema < sma
        and high_five_bars_ago < ema
        and high_two_bars_ago > ema
        and previous_close < ema
        and (offset_ema < sma or not force_ema_trend)
    )
    return bull, bear


class _RollingSma:
    """Calculate a Pine-compatible simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float:
        self._values.append(value)
        if len(self._values) == self.period:
            self.value = sum(self._values) / self.period
            self.initialized = True
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._values.clear()


class _PineEma:
    """Calculate an EMA seeded by the first complete source SMA."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._seed: list[float] = []
        self._alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> float:
        if not self.initialized:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
                self.initialized = True
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._seed.clear()


class _WilderAverage:
    """Calculate a Wilder average seeded by a complete source SMA."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._seed: list[float] = []

    def update(self, value: float) -> float:
        if not self.initialized:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
                self.initialized = True
        else:
            self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._seed.clear()


class _WilderAtr:
    """Calculate Pine ATR from true range and a Wilder average."""

    def __init__(self, period: int) -> None:
        self._average = _WilderAverage(period)
        self._previous_close: float | None = None

    @property
    def value(self) -> float:
        return self._average.value

    @property
    def initialized(self) -> bool:
        return self._average.initialized

    def update(self, high: float, low: float, close: float) -> float:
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


class DazzlingBoltsTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smma_period: PositiveInt = 10
    ema_period: PositiveInt = 55
    sma_period: PositiveInt = 110
    force_ema_trend: bool = True
    ema_offset: PositiveInt = 6
    enable_longs: bool = True
    enable_shorts: bool = True
    atr_period: PositiveInt = 12
    atr_multiplier: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 50000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 10
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DazzlingBoltsTrendFollowing(Strategy):
    """Trade the FMZ Dazzling Bolts bounce signals with fixed ATR brackets."""

    def __init__(self, config: DazzlingBoltsTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._smma = _WilderAverage(config.smma_period)
        self._ema = _PineEma(config.ema_period)
        self._sma = _RollingSma(config.sma_period)
        self._atr = _WilderAtr(config.atr_period)
        history_size = max(5, config.ema_offset)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._highs: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._ema_history: deque[float] = deque(maxlen=config.ema_offset)
        self._previous_smma: float | None = None
        self._previous_sma: float | None = None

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

        previous_smma = self._previous_smma
        previous_sma = self._previous_sma
        smma, ema, sma, atr, bull, bear, ready = self._update(bar)
        if not ready or previous_smma is None or previous_sma is None:
            return

        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            and _crossed_over(previous_smma, previous_sma, smma, sma)
        ):
            self._close_position()
            return
        if (
            self.portfolio.is_net_short(self.config.instrument_id)
            and _crossed_under(previous_smma, previous_sma, smma, sma)
        ):
            self._close_position()
            return

        if self._has_position_or_orders():
            return
        if bull and self.config.enable_longs:
            self._enter_with_bracket(OrderSide.BUY, bar.close.as_double(), atr)
        elif bear and self.config.enable_shorts:
            self._enter_with_bracket(OrderSide.SELL, bar.close.as_double(), atr)

    def _update(self, bar: Bar) -> tuple[float, float, float, float, bool, bool, bool]:
        """Update state and return indicator values, signals, and readiness."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        smma = self._smma.update(close)
        ema = self._ema.update(close)
        sma = self._sma.update(close)
        atr = self._atr.update(high, low, close)
        enough_history = (
            len(self._lows) >= 5
            and len(self._highs) >= 5
            and len(self._closes) >= 1
            and len(self._ema_history) >= self.config.ema_offset
        )
        ready = (
            self._smma.initialized
            and self._ema.initialized
            and self._sma.initialized
            and self._atr.initialized
            and enough_history
        )
        bull = False
        bear = False
        if ready:
            bull, bear = _bounce_signals(
                smma,
                ema,
                sma,
                self._lows[-5],
                self._lows[-2],
                self._highs[-5],
                self._highs[-2],
                self._closes[-1],
                self._ema_history[-self.config.ema_offset],
                self.config.force_ema_trend,
            )
            self._previous_smma = smma
            self._previous_sma = sma

        self._lows.append(low)
        self._highs.append(high)
        self._closes.append(close)
        if self._ema.initialized:
            self._ema_history.append(ema)
        return smma, ema, sma, atr, bull, bear, ready

    def _has_position_or_orders(self) -> bool:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return True
        if self.portfolio.is_net_short(self.config.instrument_id):
            return True
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter_with_bracket(self, side: OrderSide, signal_close: float, atr: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(signal_close)
        if quantity is None:
            return

        distance = atr * self.config.atr_multiplier
        if side == OrderSide.BUY:
            take_profit = signal_close + distance
            stop_loss = signal_close - distance
        else:
            take_profit = signal_close - distance
            stop_loss = signal_close + distance
        if distance <= 0.0 or take_profit <= 0.0 or stop_loss <= 0.0:
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_loss),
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
                strategy_slug="dazzling-bolts-trend-following", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dazzling-bolts-trend-following", instrument_id=str(self.config.instrument_id),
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
        self._smma.reset()
        self._ema.reset()
        self._sma.reset()
        self._atr.reset()
        self._lows.clear()
        self._highs.clear()
        self._closes.clear()
        self._ema_history.clear()
        self._previous_smma = None
        self._previous_sma = None
