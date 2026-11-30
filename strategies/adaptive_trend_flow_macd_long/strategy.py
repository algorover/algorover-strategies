from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _population_stdev(values: deque[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


class AdaptiveTrendFlowMacdLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 2
    smooth_len: PositiveInt = 2
    sensitivity: PositiveFloat = 2.0
    use_sma_filter: bool = True
    sma_length: PositiveInt = 3
    use_macd_filter: bool = True
    macd_fast_length: PositiveInt = 2
    macd_slow_length: PositiveInt = 5
    macd_signal_length: PositiveInt = 2
    order_fraction: PositiveFloat
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = None
    warmup_days: PositiveInt = 30


class AdaptiveTrendFlowMacdLong(Strategy):
    """Adaptive trend-flow long with SMA and MACD filters; close-only shorts.

    FMZ index 5261 (Adaptive-Trend-Flow-Multiple-Filter-Trading-Strategy.md).
    EMA channel trend state flips on upper/lower breach; long on bullish transition
    with SMA/MACD filters; ``strategy.close`` on bearish transition (no short entry).
    Source ``period: 45m`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``; lengths
    rescaled ×45/60 (sma 4→3, macd slow 7→5). ``order_fraction`` replaces Pine
    equity×leverage sizing; alert JSON omitted.

    Changelog:
    - 2026-08-20: gate readiness on enabled filters only (MACD off no longer waits
      on signal EMA init).
    """

    def __init__(self, config: AdaptiveTrendFlowMacdLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        self._typical: deque[float] = deque(maxlen=length * 2 + 2)
        self._vol_window: deque[float] = deque(maxlen=length + 1)
        self._fast_ema = ExponentialMovingAverage(length)
        self._slow_ema = ExponentialMovingAverage(length * 2)
        self._vol_smooth = ExponentialMovingAverage(int(config.smooth_len))
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._trend = 0
        self._prev_trend = 0
        self._ready = False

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
        long_sig, close_long = self._advance(bar, trade=True)
        if not self._ready or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if long_sig and not is_long:
            self._enter(OrderSide.BUY, close)
        elif close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        typical = (high + low + close) / 3.0
        self._typical.append(typical)
        self._vol_window.append(typical)
        self._fast_ema.update_raw(typical)
        self._slow_ema.update_raw(typical)
        self._sma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        if not (
            self._fast_ema.initialized
            and self._slow_ema.initialized
            and len(self._vol_window) >= int(self.config.length)
        ):
            return False, False

        basis = (self._fast_ema.value + self._slow_ema.value) / 2.0
        vol = _population_stdev(self._vol_window)
        self._vol_smooth.update_raw(vol)
        if not self._vol_smooth.initialized:
            return False, False
        upper = basis + self._vol_smooth.value * float(self.config.sensitivity)
        lower = basis - self._vol_smooth.value * float(self.config.sensitivity)

        prev_trend = self._trend
        if self._trend == 0:
            self._trend = 1 if close > basis else -1
        elif self._trend == 1:
            if close < lower:
                self._trend = -1
        else:
            if close > upper:
                self._trend = 1

        macd_line = self._macd_fast.value - self._macd_slow.value
        self._macd_signal.update_raw(macd_line)
        if self.config.use_macd_filter and not self._macd_signal.initialized:
            return False, False
        if self.config.use_sma_filter and not self._sma.initialized:
            return False, False

        sma_ok = close > self._sma.value if self.config.use_sma_filter else True
        macd_ok = macd_line > self._macd_signal.value if self.config.use_macd_filter else True
        long_signal = self._trend == 1 and prev_trend == -1 and sma_ok and macd_ok
        short_signal = self._trend == -1 and prev_trend == 1
        self._prev_trend = self._trend
        self._ready = True
        if not trade:
            return False, False
        return long_signal, short_signal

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
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-trend-flow-macd-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-trend-flow-macd-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._typical.clear()
        self._vol_window.clear()
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._vol_smooth.reset()
        self._sma.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._trend = 0
        self._prev_trend = 0
        self._ready = False
