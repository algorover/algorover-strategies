from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log10

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def calculate_choppiness(
    *,
    true_ranges: list[float],
    highs: list[float],
    lows: list[float],
) -> float | None:
    """Return the Pine-compatible choppiness value for one complete window."""
    if not true_ranges or len(true_ranges) != len(highs) or len(highs) != len(lows):
        return None
    price_range = max(highs) - min(lows)
    tr_sum = sum(true_ranges)
    if price_range <= 0.0 or tr_sum <= 0.0 or len(true_ranges) <= 1:
        return None
    return 100.0 * log10(tr_sum / price_range) / log10(len(true_ranges))


def evaluate_signal(
    *,
    previous_choppiness: float | None,
    choppiness: float | None,
    close: float,
    ema: float,
    direction: int,
    upper_band: float = 61.8,
) -> tuple[bool, bool]:
    """Return long and short signals from the source's shared crossunder trigger."""
    crossed_under = (
        previous_choppiness is not None
        and choppiness is not None
        and previous_choppiness >= upper_band
        and choppiness < upper_band
    )
    return (
        crossed_under and close > ema and direction > 0,
        crossed_under and close < ema and direction < 0,
    )


def update_renko_direction(
    *,
    anchor: float,
    direction: int,
    close: float,
    box_size: float,
) -> tuple[float, int]:
    """Advance the close-source Renko anchor and its persistent direction."""
    if box_size <= 0.0:
        return anchor, direction
    if close > anchor + box_size:
        return close, 1
    if close < anchor - box_size:
        return close, -1
    return anchor, direction


class AtrVolatilityIndexTrendTrackingConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    renko_atr_period: PositiveInt = 14
    chop_length: PositiveInt = 14
    ema_period: PositiveInt = 8
    allocation_percent: PositiveFloat = 10.0
    take_profit_ticks: PositiveFloat = 20.0
    stop_loss_ticks: PositiveFloat = 10.0
    warmup_days: PositiveInt = 20


class AtrVolatilityIndexTrendTracking(Strategy):
    """Trade Renko direction when choppiness crosses below its upper band.

    The source uses daily close-source ATR Renko assignment, an EMA momentum
    check, and the same upper-band crossunder for both entry directions. Fixed
    profit and loss distances are expressed in instrument ticks.
    """

    def __init__(self, config: AtrVolatilityIndexTrendTrackingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.renko_atr_period))
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._true_ranges: deque[float] = deque(maxlen=int(config.chop_length))
        self._highs: deque[float] = deque(maxlen=int(config.chop_length))
        self._lows: deque[float] = deque(maxlen=int(config.chop_length))
        self._previous_close: float | None = None
        self._previous_choppiness: float | None = None
        self._renko_anchor = 0.0
        self._direction = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and self._bracket_hit(long=True, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()
            is_long = False
        elif is_short and self._bracket_hit(long=False, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()
            is_short = False

        long_signal, short_signal = self._advance(bar, trade=True)
        if self._has_pending() or (not long_signal and not short_signal):
            return

        reference_price = bar.close.as_double()
        tick_size = self.instrument.price_increment.as_double()
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._enter(OrderSide.BUY, reference_price):
                self._stop_price = reference_price - tick_size * self.config.stop_loss_ticks
                self._take_profit_price = (
                    reference_price + tick_size * self.config.take_profit_ticks
                )
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self._enter(OrderSide.SELL, reference_price):
                self._stop_price = reference_price + tick_size * self.config.stop_loss_ticks
                self._take_profit_price = (
                    reference_price - tick_size * self.config.take_profit_ticks
                )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )

        self._atr.handle_bar(bar)
        self._ema.update_raw(close)
        self._true_ranges.append(true_range)
        self._highs.append(high)
        self._lows.append(low)

        if self._atr.initialized:
            self._renko_anchor, self._direction = update_renko_direction(
                anchor=self._renko_anchor,
                direction=self._direction,
                close=close,
                box_size=float(self._atr.value),
            )

        choppiness = None
        if len(self._true_ranges) == int(self.config.chop_length):
            choppiness = calculate_choppiness(
                true_ranges=list(self._true_ranges),
                highs=list(self._highs),
                lows=list(self._lows),
            )

        signals = (False, False)
        if trade and self._atr.initialized and self._ema.initialized:
            signals = evaluate_signal(
                previous_choppiness=self._previous_choppiness,
                choppiness=choppiness,
                close=close,
                ema=float(self._ema.value),
                direction=self._direction,
            )

        self._previous_close = close
        if choppiness is not None:
            self._previous_choppiness = choppiness
        return signals

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_bracket(self) -> None:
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

    def _enter(self, side: OrderSide, reference_price: float) -> bool:
        assert self.instrument is not None
        if reference_price <= 0.0:
            return False
        try:
            equity, gross, reserved = sizing_snapshot(self, reference_price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=reference_price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=reference_price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": reference_price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError): emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": reference_price})
            return False
        if quantity.as_double() <= 0.0:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._ema.reset()
        self._true_ranges.clear()
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._previous_choppiness = None
        self._renko_anchor = 0.0
        self._direction = 0
        self._clear_bracket()
