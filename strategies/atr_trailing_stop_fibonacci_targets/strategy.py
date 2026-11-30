from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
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


@dataclass(frozen=True)
class _SignalResult:
    """Values produced by the source calculation for one completed bar."""

    long_entry: bool
    short_entry: bool
    trend: int | None
    trail_stop: float | None
    fib_levels: tuple[float, float, float] | None


class _AtrFibSignal:
    """Reproduce the Pine close-history, trail-stop, and Fibonacci calculations."""

    def __init__(
        self,
        atr_factor: float,
        fib1_level: float,
        fib2_level: float,
        fib3_level: float,
    ) -> None:
        self.atr_factor = atr_factor
        self.fib_levels = (fib1_level, fib2_level, fib3_level)
        self._closes: list[float] = []
        self._previous_trend: int | None = None

    def update(self, high: float, low: float, close: float, atr: float | None) -> _SignalResult:
        """Return source values, with entries disabled until all history is available."""
        if atr is None or len(self._closes) < 2:
            self._append_close(close)
            return _SignalResult(False, False, None, None, None)

        previous_close = self._closes[-1]
        two_bars_ago_close = self._closes[-2]
        loss = self.atr_factor * atr

        if previous_close > two_bars_ago_close:
            trend_up = max(close - loss, previous_close)
        else:
            trend_up = close - loss

        if previous_close < two_bars_ago_close:
            trend_down = min(close + loss, previous_close)
        else:
            trend_down = close + loss

        if close > two_bars_ago_close:
            trend = 1
        elif close < two_bars_ago_close:
            trend = -1
        else:
            trend = 0
        trail_stop = trend_up if trend == 1 else trend_down

        fib_values: tuple[float, float, float] | None = None
        if self._previous_trend is not None and trend != self._previous_trend:
            extreme = high if trend > self._previous_trend else low
            fib_values = tuple(
                extreme + (trail_stop - extreme) * level / 100.0
                for level in self.fib_levels
            )

        long_entry = close > trail_stop and previous_close <= trail_stop
        short_entry = close < trail_stop and previous_close >= trail_stop
        self._previous_trend = trend
        self._append_close(close)
        return _SignalResult(long_entry, short_entry, trend, trail_stop, fib_values)

    def _append_close(self, close: float) -> None:
        self._closes.append(close)
        if len(self._closes) > 2:
            self._closes.pop(0)

    def reset(self) -> None:
        self._closes.clear()
        self._previous_trend = None


class AtrTrailingStopFibonacciTargetsConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 5
    atr_factor: PositiveFloat = 3.5
    fib1_level: PositiveFloat = 61.8
    fib2_level: PositiveFloat = 78.6
    fib3_level: PositiveFloat = 88.6
    warmup_days: PositiveInt = 14


class AtrTrailingStopFibonacciTargets(Strategy):
    """Trade both directions from the source ATR trail-stop entry conditions."""

    def __init__(self, config: AtrTrailingStopFibonacciTargetsConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._signal = _AtrFibSignal(
            atr_factor=config.atr_factor,
            fib1_level=config.fib1_level,
            fib2_level=config.fib2_level,
            fib3_level=config.fib3_level,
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
        result = self._update(bar)
        if not self.atr.initialized or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()

        # The source only plots Fibonacci values; it does not submit exit orders.
        if result.long_entry:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif result.short_entry:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _update(self, bar: Bar) -> _SignalResult:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        atr = self.atr.value if self.atr.initialized else None
        return self._signal.update(high, low, close, atr)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        """Return venue-normalized quantity or None when balance is unavailable."""
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._signal.reset()
