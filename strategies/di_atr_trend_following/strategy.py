from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def trend_signal(
    *,
    di_plus: float,
    di_minus: float,
    close: float,
    trend_ma: float,
    strength_threshold: float,
) -> int:
    """Return 1 for long, -1 for short, and 0 when neither filter passes."""
    if di_plus > di_minus + strength_threshold and close > trend_ma:
        return 1
    if di_minus > di_plus + strength_threshold and close < trend_ma:
        return -1
    return 0


def touched_exit(
    *,
    high: float,
    low: float,
    is_long: bool,
    stop_price: float,
    take_profit_price: float,
) -> bool:
    """Return whether a bar touched either fixed exit level."""
    if stop_price <= 0.0 or take_profit_price <= 0.0:
        return False
    if is_long:
        return low <= stop_price or high >= take_profit_price
    return high >= stop_price or low <= take_profit_price


class WilderDirectionalMovement:
    """Incremental Wilder DI calculation matching the directional inputs of DMI."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.reset()

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_high is None:
            true_range = high - low
            plus_dm = 0.0
            minus_dm = 0.0
        else:
            up_move = high - self._previous_high
            down_move = self._previous_low - low
            plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
            minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        self._count += 1

        if self._count <= self.period:
            self._true_range_sum += true_range
            self._plus_dm_sum += plus_dm
            self._minus_dm_sum += minus_dm
            if self._count == self.period:
                self._smoothed_true_range = self._true_range_sum / self.period
                self._smoothed_plus_dm = self._plus_dm_sum / self.period
                self._smoothed_minus_dm = self._minus_dm_sum / self.period
            return

        alpha = 1.0 / self.period
        self._smoothed_true_range += alpha * (true_range - self._smoothed_true_range)
        self._smoothed_plus_dm += alpha * (plus_dm - self._smoothed_plus_dm)
        self._smoothed_minus_dm += alpha * (minus_dm - self._smoothed_minus_dm)

    @property
    def initialized(self) -> bool:
        return self._count >= self.period

    @property
    def di_plus(self) -> float:
        if self._smoothed_true_range <= 0.0:
            return 0.0
        return 100.0 * self._smoothed_plus_dm / self._smoothed_true_range

    @property
    def di_minus(self) -> float:
        if self._smoothed_true_range <= 0.0:
            return 0.0
        return 100.0 * self._smoothed_minus_dm / self._smoothed_true_range

    def reset(self) -> None:
        self._count = 0
        self._previous_high: float | None = None
        self._previous_low = 0.0
        self._previous_close = 0.0
        self._true_range_sum = 0.0
        self._plus_dm_sum = 0.0
        self._minus_dm_sum = 0.0
        self._smoothed_true_range = 0.0
        self._smoothed_plus_dm = 0.0
        self._smoothed_minus_dm = 0.0


class DiAtrTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Directional movement trend strategy with fixed ATR-managed exits."""

    instrument_id: InstrumentId
    bar_type: BarType
    di_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    trend_filter_length: PositiveInt = 20
    strength_threshold: PositiveFloat = 20.0
    atr_length: PositiveInt = 14
    atr_stop_multiplier: PositiveFloat = 1.5
    atr_take_profit_multiplier: PositiveFloat = 2.5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.32
    warmup_days: PositiveInt = 30


class DiAtrTrendFollowing(Strategy):
    """Follow strong DI trends confirmed by a close-versus-SMA filter.

    A qualifying signal opens or reverses the position. Repeated signals in
    the held direction refresh the absolute ATR stop and take-profit levels,
    matching the source variable assignment on every qualifying bar.
    """

    def __init__(self, config: DiAtrTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._reverse_signal = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.dmi = WilderDirectionalMovement(config.di_length)
        self.trend_ma = SimpleMovingAverage(config.trend_filter_length)
        self.atr = AverageTrueRange(config.atr_length)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._update(bar)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and (self._exit_pending or min(self._stop_price, self._take_profit_price) <= 0 or touched_exit(
            high=high,
            low=low,
            is_long=is_long,
            stop_price=self._stop_price,
            take_profit_price=self._take_profit_price,
        )):
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if self._exit_pending:
            self._exit_pending = False
            self._clear_exit_levels()
            return
        if not (self.dmi.initialized and self.trend_ma.initialized and self.atr.initialized):
            return

        signal = trend_signal(
            di_plus=self.dmi.di_plus,
            di_minus=self.dmi.di_minus,
            close=close,
            trend_ma=self.trend_ma.value,
            strength_threshold=float(self.config.strength_threshold),
        )
        if not (is_long or is_short):
            signal = self._reverse_signal or signal
        if signal == 0:
            return
        if (signal > 0 and is_short) or (signal < 0 and is_long):
            self._reverse_signal = signal
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        atr = self.atr.value
        stop_distance = atr * float(self.config.atr_stop_multiplier)
        target_distance = atr * float(self.config.atr_take_profit_multiplier)
        if is_long or is_short:
            self._set_exit_levels(close, stop_distance, target_distance, is_long=is_long)
        else:
            self._enter(OrderSide.BUY if signal > 0 else OrderSide.SELL, close, stop_distance, target_distance)

    def _update(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.dmi.update(high, low, close)
        self.trend_ma.update_raw(close)
        self.atr.update_raw(high, low, close)

    def _set_exit_levels(
        self,
        close: float,
        stop_distance: float,
        target_distance: float,
        *,
        is_long: bool,
    ) -> bool:
        if stop_distance <= 0 or target_distance <= 0 or close <= 0:
            return False
        if (is_long and stop_distance >= close) or (not is_long and target_distance >= close):
            return False
        if is_long:
            self._stop_price = close - stop_distance
            self._take_profit_price = close + target_distance
        else:
            self._stop_price = close + stop_distance
            self._take_profit_price = close - target_distance
        return True

    def _clear_exit_levels(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float, stop_distance: float, target_distance: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        if not self._set_exit_levels(price, stop_distance, target_distance, is_long=side == OrderSide.BUY):
            return
        self._reverse_signal = 0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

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
                strategy_slug="di-atr-trend-following", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="di-atr-trend-following", instrument_id=str(self.config.instrument_id),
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
        self._reverse_signal = 0
        self._exit_pending = False
        self.dmi.reset()
        self.trend_ma.reset()
        self.atr.reset()
        self._clear_exit_levels()
