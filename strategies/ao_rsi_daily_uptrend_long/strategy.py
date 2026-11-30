from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _MidpointAo:
    """Awesome Oscillator: SMA(midpoint,5) - SMA(midpoint,34)."""

    def __init__(self) -> None:
        self._short: deque[float] = deque(maxlen=5)
        self._long: deque[float] = deque(maxlen=34)
        self.history: deque[float] = deque(maxlen=5)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float) -> None:
        midpoint = (high + low) / 2.0
        self._short.append(midpoint)
        self._long.append(midpoint)
        if len(self._long) == self._long.maxlen:
            short_sma = sum(self._short) / len(self._short)
            long_sma = sum(self._long) / len(self._long)
            self.value = short_sma - long_sma
            self.history.appendleft(self.value)

    def at(self, offset: int) -> float | None:
        if offset >= len(self.history):
            return None
        return self.history[offset]

    def reset(self) -> None:
        self._short.clear()
        self._long.clear()
        self.history.clear()
        self.value = None


class _MacdGoodFilter:
    """``ta.lowest(macd_signal, 30) >= 0`` on the hourly chart."""

    def __init__(self, period: int = 30) -> None:
        self._signal = ExponentialMovingAverage(9)
        self._fast = ExponentialMovingAverage(12)
        self._slow = ExponentialMovingAverage(26)
        self._window: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self._window) == self._window.maxlen

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if self._fast.initialized and self._slow.initialized:
            macd = float(self._fast.value) - float(self._slow.value)
            self._signal.update_raw(macd)
            if self._signal.initialized:
                self._window.append(float(self._signal.value))

    @property
    def good(self) -> bool:
        return self.initialized and min(self._window) >= 0.0

    def reset(self) -> None:
        self._signal.reset()
        self._fast.reset()
        self._slow.reset()
        self._window.clear()


class _DailyTrend:
    def __init__(self, len1: int, len2: int, len3: int) -> None:
        self._ma1 = SimpleMovingAverage(len1)
        self._ma2 = SimpleMovingAverage(len2)
        self._ma3 = SimpleMovingAverage(len3)
        self._ma1_history: deque[float] = deque(maxlen=12)
        self._ma2_history: deque[float] = deque(maxlen=12)
        self._ma3_history: deque[float] = deque(maxlen=12)
        self.close = 0.0
        self.ma1 = 0.0
        self.ma2 = 0.0
        self.ma3 = 0.0
        self.ready = False

    def update(self, close: float) -> None:
        self.close = close
        self._ma1.update_raw(close)
        self._ma2.update_raw(close)
        self._ma3.update_raw(close)
        if self._ma1.initialized and self._ma2.initialized and self._ma3.initialized:
            self.ma1 = float(self._ma1.value)
            self.ma2 = float(self._ma2.value)
            self.ma3 = float(self._ma3.value)
            self._ma1_history.appendleft(self.ma1)
            self._ma2_history.appendleft(self.ma2)
            self._ma3_history.appendleft(self.ma3)
            self.ready = True

    def uptrend1(self) -> bool:
        return self.ready and self.close > self.ma1 and self.ma1 > self.ma3 and self.ma2 > self.ma3

    def uptrend2(self) -> bool:
        if not self.ready or len(self._ma3_history) < 12:
            return False
        low_ma1 = min(self._ma1_history)
        low_ma2 = min(self._ma2_history)
        low_ma3 = min(self._ma3_history)
        return low_ma1 > low_ma3 and low_ma2 > low_ma3

    def reset(self) -> None:
        self._ma1.reset()
        self._ma2.reset()
        self._ma3.reset()
        self._ma1_history.clear()
        self._ma2_history.clear()
        self._ma3_history.clear()
        self.ready = False


class AoRsiDailyUptrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AoRsiDailyUptrendLong(Strategy):
    """AO + RSI + daily SMA stack long with MACD filter; flat on bearish AO rules.

    FMZ index 5545 (Dual-Moving-Average-Crossover-Trend-Strategy.md / SteffVans Pine).
    Executable Pine: ``buyCondition = cross1..cross4`` opens long; ``sellCondition = s1|s2``
    closes via ``strategy.close``. Daily ``request.security`` MAs gate ``uptrend1/2``; hourly
    AO/RSI/MACD filters on chart TF. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL`` plus
    ``1-DAY-LAST-EXTERNAL`` daily feed. Nautilus RSI scaled ×100 vs Pine 0–100 thresholds.
    """

    def __init__(self, config: AoRsiDailyUptrendLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self._ao = _MidpointAo()
        self._rsi = RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)
        self._macd_good = _MacdGoodFilter()
        self._daily = _DailyTrend(5, 10, 20)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._daily.update(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._daily.update(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if buy_sig and sell_sig:
            sell_sig = False
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if sell_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if buy_sig and not is_long:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ao.update(high, low)
        self._rsi.update_raw(close)
        self._macd_good.update(close)
        buy_sig = sell_sig = False
        if not trade or not self._ao.initialized or not self._rsi.initialized:
            return buy_sig, sell_sig
        ao0 = self._ao.at(0)
        ao1 = self._ao.at(1)
        ao2 = self._ao.at(2)
        ao3 = self._ao.at(3)
        ao4 = self._ao.at(4)
        if ao0 is None or ao1 is None or ao2 is None:
            return buy_sig, sell_sig
        rsi = float(self._rsi.value) * 100.0
        good = self._macd_good.good
        uptrend1 = self._daily.uptrend1()
        uptrend2 = self._daily.uptrend2()
        cross1 = ao0 > ao1 and ao1 < ao2 and ao0 > 0 and good and rsi >= 60 and uptrend1
        cross2 = ao0 > 0 and ao1 < 0 and good and rsi >= 50 and uptrend1
        cross3 = ao0 > 0 and ao1 < 0 and not good and uptrend2 and uptrend1
        cross4 = (
            ao3 is not None
            and ao4 is not None
            and ao0 > ao1
            and ao1 > ao2
            and ao2 < ao3
            and ao3 < ao4
            and not good
            and uptrend2
            and uptrend1
        )
        buy_sig = cross1 or cross2 or cross3 or cross4
        s1 = (
            ao3 is not None
            and ao0 < ao1
            and ao1 < ao2
            and ao2 < ao3
            and ao0 > 0
            and rsi < 50
            and self._daily.close < self._daily.ma1
        )
        s2 = ao0 < 0 and ao2 is not None and ao0 < ao2 and rsi < 50 and self._daily.close < self._daily.ma1
        sell_sig = s1 or s2
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ao_rsi_daily_uptrend_long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="ao_rsi_daily_uptrend_long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._ao.reset()
        self._rsi.reset()
        self._macd_good.reset()
        self._daily.reset()
