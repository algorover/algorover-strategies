from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _MacdLine:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast_a = 2.0 / (fast + 1)
        self._slow_a = 2.0 / (slow + 1)
        self._fast: float | None = None
        self._slow: float | None = None
        self.macd = 0.0
        self.signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._fast = close if self._fast is None else self._fast_a * close + (1 - self._fast_a) * self._fast
        self._slow = close if self._slow is None else self._slow_a * close + (1 - self._slow_a) * self._slow
        if self._fast is None or self._slow is None:
            return
        self.macd = self._fast - self._slow
        self.signal = self.macd if not self.initialized else self.signal
        self.initialized = True


class _StochKd:
    def __init__(self, length: int, smooth_k: int, smooth_d: int) -> None:
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._raw_k: deque[float] = deque(maxlen=smooth_k)
        self._k_hist: deque[float] = deque(maxlen=smooth_d)
        self.k = 50.0
        self.d = 50.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return
        hh = max(self._highs)
        ll = min(self._lows)
        raw = 50.0 if hh == ll else 100.0 * (close - ll) / (hh - ll)
        self._raw_k.append(raw)
        if len(self._raw_k) < self._raw_k.maxlen:
            return
        self.k = sum(self._raw_k) / len(self._raw_k)
        self._k_hist.append(self.k)
        if len(self._k_hist) < self._k_hist.maxlen:
            return
        self.d = sum(self._k_hist) / len(self._k_hist)
        self.initialized = True


class BullMarketCowabungaIndicatorFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    slow_stoch_length: PositiveInt = 162
    slow_stoch_k: PositiveInt = 48
    slow_stoch_d: PositiveInt = 48
    fast_stoch_length: PositiveInt = 10
    fast_stoch_k: PositiveInt = 3
    fast_stoch_d: PositiveInt = 3
    slow_rsi_length: PositiveInt = 240
    fast_rsi_length: PositiveInt = 9
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    ema_trigger_length: PositiveInt = 5
    ema_fast_trend_length: PositiveInt = 10
    ema_mid_trend_length: PositiveInt = 80
    ema_slow_trend_length: PositiveInt = 162
    take_profit_pct: PositiveFloat = 1.0
    trail_stop_pct: PositiveFloat = 0.4
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class BullMarketCowabungaIndicatorFlip(Strategy):
    """Cowabunga-style multi-indicator bull market tracker with percent exits.

    FMZ index 4908 (Bull-Market-Tracking-System.md). Pine combines slow/fast
    stochastic, dual RSI, MACD, and EMA filters then enters on EMA5 price cross.
    Session-hours filter omitted for 24/7 crypto. Pine point take-profit 1000 and
    trail 400 converted to 1.0% / 0.4% brackets. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL`` (all indicators run on chart bars).
    """

    def __init__(self, config: BullMarketCowabungaIndicatorFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._slow_stoch = _StochKd(
            int(config.slow_stoch_length),
            int(config.slow_stoch_k),
            int(config.slow_stoch_d),
        )
        self._fast_stoch = _StochKd(
            int(config.fast_stoch_length),
            int(config.fast_stoch_k),
            int(config.fast_stoch_d),
        )
        self._slow_rsi = _WilderRsi(int(config.slow_rsi_length))
        self._fast_rsi = _WilderRsi(int(config.fast_rsi_length))
        self._macd = _MacdLine(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._ema_trigger = ExponentialMovingAverage(int(config.ema_trigger_length))
        self._ema_fast_trend = ExponentialMovingAverage(int(config.ema_fast_trend_length))
        self._ema_mid_trend = ExponentialMovingAverage(int(config.ema_mid_trend_length))
        self._ema_slow_trend = ExponentialMovingAverage(int(config.ema_slow_trend_length))
        self._prev_close: float | None = None
        self._prev_ema_trigger: float | None = None
        self._peak = 0.0
        self._trough = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long and self._manage_long(high=high, low=low):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_trail()
            is_long = False
        elif is_short and self._manage_short(high=high, low=low):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_trail()
            is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._peak = close
            self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct) / 100.0)
        elif signals["short"] and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._trough = close
            self._take_profit_price = close * (1.0 - float(self.config.take_profit_pct) / 100.0)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._slow_stoch.update(high, low, close)
        self._fast_stoch.update(high, low, close)
        self._slow_rsi.update(close)
        self._fast_rsi.update(close)
        self._macd.update(close)
        self._ema_trigger.update_raw(close)
        self._ema_fast_trend.update_raw(close)
        self._ema_mid_trend.update_raw(close)
        self._ema_slow_trend.update_raw(close)

        long_sig = short_sig = False
        if trade and self._ready():
            ema_trig = float(self._ema_trigger.value)
            cross_up = (
                self._prev_close is not None
                and self._prev_ema_trigger is not None
                and _crossed_over(self._prev_close, self._prev_ema_trigger, close, ema_trig)
            )
            cross_down = (
                self._prev_close is not None
                and self._prev_ema_trigger is not None
                and _crossed_under(self._prev_close, self._prev_ema_trigger, close, ema_trig)
            )
            slow_ok = (
                self._slow_rsi.value <= 80.0
                and self._slow_stoch.k >= self._slow_stoch.d
                and self._slow_stoch.k <= 80.0
                and float(self._ema_mid_trend.value) >= float(self._ema_slow_trend.value)
            )
            fast_long_ok = (
                self._fast_rsi.value <= 80.0
                and self._fast_stoch.k >= self._fast_stoch.d
                and self._fast_stoch.k <= 80.0
                and self._macd.macd >= 0.0
                and float(self._ema_trigger.value) >= float(self._ema_fast_trend.value)
            )
            fast_short_ok = (
                self._fast_rsi.value >= 20.0
                and self._fast_stoch.k <= self._fast_stoch.d
                and self._fast_stoch.k >= 20.0
                and self._macd.macd <= 0.0
                and float(self._ema_trigger.value) <= float(self._ema_fast_trend.value)
            )
            slow_short_ok = (
                self._slow_rsi.value >= 20.0
                and self._slow_stoch.k <= self._slow_stoch.d
                and self._slow_stoch.k >= 20.0
                and float(self._ema_mid_trend.value) <= float(self._ema_slow_trend.value)
            )
            long_sig = cross_up and slow_ok and fast_long_ok
            short_sig = cross_down and slow_short_ok and fast_short_ok

        if self._ema_trigger.initialized:
            self._prev_close = close
            self._prev_ema_trigger = float(self._ema_trigger.value)
        if not trade:
            return None
        if not self._ready():
            return None
        return {"long": long_sig, "short": short_sig}

    def _ready(self) -> bool:
        return (
            self._slow_stoch.initialized
            and self._fast_stoch.initialized
            and self._slow_rsi.initialized
            and self._fast_rsi.initialized
            and self._macd.initialized
            and self._ema_trigger.initialized
            and self._ema_fast_trend.initialized
            and self._ema_mid_trend.initialized
            and self._ema_slow_trend.initialized
        )

    def _manage_long(self, *, high: float, low: float) -> bool:
        if self._peak <= 0.0:
            return False
        self._peak = max(self._peak, high)
        trail = self._peak * (1.0 - float(self.config.trail_stop_pct) / 100.0)
        if low <= trail:
            return True
        return self._take_profit_price > 0.0 and high >= self._take_profit_price

    def _manage_short(self, *, high: float, low: float) -> bool:
        if self._trough <= 0.0:
            return False
        self._trough = min(self._trough, low)
        trail = self._trough * (1.0 + float(self.config.trail_stop_pct) / 100.0)
        if high >= trail:
            return True
        return self._take_profit_price > 0.0 and low <= self._take_profit_price

    def _clear_trail(self) -> None:
        self._peak = 0.0
        self._trough = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
                strategy_slug="bull-market-cowabunga-indicator-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bull-market-cowabunga-indicator-flip", instrument_id=str(self.config.instrument_id),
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
        self._slow_stoch = _StochKd(
            int(self.config.slow_stoch_length),
            int(self.config.slow_stoch_k),
            int(self.config.slow_stoch_d),
        )
        self._fast_stoch = _StochKd(
            int(self.config.fast_stoch_length),
            int(self.config.fast_stoch_k),
            int(self.config.fast_stoch_d),
        )
        self._slow_rsi = _WilderRsi(int(self.config.slow_rsi_length))
        self._fast_rsi = _WilderRsi(int(self.config.fast_rsi_length))
        self._macd = _MacdLine(int(self.config.macd_fast), int(self.config.macd_slow), int(self.config.macd_signal))
        self._ema_trigger.reset()
        self._ema_fast_trend.reset()
        self._ema_mid_trend.reset()
        self._ema_slow_trend.reset()
        self._prev_close = None
        self._prev_ema_trigger = None
        self._clear_trail()

        return True
