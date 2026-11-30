from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _rolling_stdev(values: deque[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return sqrt(var)


class CandleHeightEmaBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    use_ema_filter: bool = True
    ema_filter_length: PositiveInt = 55
    candle_count: PositiveInt = 4
    exit_ema_length: PositiveInt = 12
    exit_std_dev_multiplier: PositiveFloat = 0.5
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class CandleHeightEmaBreakout(Strategy):
    """Prior N-bar high/low breakout with EMA filter and std-dev exit bands.

    FMZ index 3304 (Multi-EMA-RSI-and-Standard-Deviation-Based-Exit-Candlestick-
    Height-Breakout-Trading-Strategy.md). Executable Pine: long when close breaks
    above ``ta.highest(high[1], N)`` with optional EMA filter; short on lowest
    low break; exit long when close falls below upper std-dev band around exit
    SMA or below exit EMA. Overview RSI thresholds are not in executable Pine.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-14: exit SMA/stdev/EMA include current bar close like Pine ``ta.*``.
    """

    def __init__(self, config: CandleHeightEmaBreakoutConfig) -> None:
        super().__init__(config)
        if config.candle_count < 3:
            raise ValueError("candle_count must be >= 3")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_filter = ExponentialMovingAverage(int(config.ema_filter_length))
        self._exit_ema = ExponentialMovingAverage(int(config.exit_ema_length))
        self._highs: deque[float] = deque(maxlen=int(config.candle_count) + 1)
        self._lows: deque[float] = deque(maxlen=int(config.candle_count) + 1)
        self._closes: deque[float] = deque(maxlen=int(config.exit_ema_length))
        self._in_long = False
        self._in_short = False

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
            self._warmup(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if len(self._highs) < int(self.config.candle_count):
            self._warmup(bar)
            return
        if not self._ema_filter.initialized or not self._exit_ema.initialized:
            self._warmup(bar)
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        highest_n = max(list(self._highs)[-int(self.config.candle_count) :])
        lowest_n = min(list(self._lows)[-int(self.config.candle_count) :])
        ema_filter = float(self._ema_filter.value)
        exit_closes = deque(self._closes, maxlen=int(self.config.exit_ema_length))
        exit_closes.append(close)
        if len(exit_closes) < int(self.config.exit_ema_length):
            self._warmup(bar)
            return
        ema_k = 2.0 / (int(self.config.exit_ema_length) + 1)
        exit_ema = close * ema_k + float(self._exit_ema.value) * (1.0 - ema_k)
        sma_exit = sum(exit_closes) / len(exit_closes)
        stdev = _rolling_stdev(exit_closes)
        if stdev is None:
            self._warmup(bar)
            return
        upper_band = sma_exit + float(self.config.exit_std_dev_multiplier) * stdev
        lower_band = sma_exit - float(self.config.exit_std_dev_multiplier) * stdev

        long_entry = (
            not self._in_long
            and not self._in_short
            and close > highest_n
            and (not self.config.use_ema_filter or close > ema_filter)
        )
        short_entry = (
            not self._in_long
            and not self._in_short
            and close < lowest_n
            and (not self.config.use_ema_filter or close < ema_filter)
        )

        if long_entry:
            self._enter(OrderSide.BUY, close)
            self._in_long = True
            self._in_short = False
        elif short_entry:
            self._enter(OrderSide.SELL, close)
            self._in_long = False
            self._in_short = True

        exit_long = self._in_long and (close < upper_band or close < exit_ema)
        exit_short = self._in_short and (close > lower_band or close > exit_ema)
        if exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._in_long = False
        elif exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._in_short = False

        self._warmup(bar)

    def _warmup(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._ema_filter.update_raw(close)
        self._exit_ema.update_raw(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
                strategy_slug="candle-height-ema-breakout", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candle-height-ema-breakout", instrument_id=str(self.config.instrument_id),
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
        self._ema_filter.reset()
        self._exit_ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._in_long = False
        self._in_short = False

        return True
