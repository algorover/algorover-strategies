from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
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


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _AdxOnly:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


def _bar_utc_date(bar: Bar):
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class AvwapSessionMacdAdxVolBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 75
    rsi_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    volume_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.0
    long_rsi_min: PositiveFloat = 30.0
    short_rsi_max: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 0.025
    take_profit_pct: PositiveFloat = 0.08
    warmup_days: PositiveInt = 90


class AvwapSessionMacdAdxVolBracketFlip(Strategy):
    """Session VWAP crossover with EMA/RSI/MACD/ADX and volume brackets.

    FMZ index 4068 (Multi-Timeframe-Volume-and-Trend-Confluence-Trading-Strategy.md).
    Long on ``crossover(close, vwap)`` with ``close > ema``, ``rsi > 30``, MACD above
    signal, and ``adx > threshold`` inside UTC session windows; short mirrored. Brackets
    use percent stop/take-profit converted from Pine XAUUSD pip distances (25/80 pips).
    FRVP midpoint is plot-only and omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AvwapSessionMacdAdxVolBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._adx = _AdxOnly(int(config.adx_length), int(config.adx_length))
        self._vol_sma = SimpleMovingAverage(int(config.volume_length))
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._vwap = 0.0
        self._prev_close: float | None = None
        self._prev_vwap: float | None = None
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
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if self._bracket_hit(high=high, low=low, long=is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending() or (not long_sig and not short_sig):
            return

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._arm_brackets(close=close, long=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._arm_brackets(close=close, long=False)
            self._enter(OrderSide.SELL, close)

    def _in_session(self, bar: Bar) -> bool:
        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).hour
        return (0 <= hour < 8) or (8 <= hour < 16) or (16 <= hour < 23)

    def _update_vwap(self, bar: Bar, close: float) -> None:
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            self._session_date = bar_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        vol = bar.volume.as_double()
        self._session_pv += close * vol
        self._session_volume += vol
        self._vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

    def _arm_brackets(self, *, close: float, long: bool) -> None:
        stop_pct = float(self.config.stop_loss_pct)
        tp_pct = float(self.config.take_profit_pct)
        if long:
            self._stop_price = close * (1.0 - stop_pct)
            self._take_profit_price = close * (1.0 + tp_pct)
        else:
            self._stop_price = close * (1.0 + stop_pct)
            self._take_profit_price = close * (1.0 - tp_pct)

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        prev_vwap = self._prev_vwap
        self._update_vwap(bar, close)
        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
        self._adx.update(high, low, close)
        self._vol_sma.update_raw(volume)

        long_sig = short_sig = False
        if (
            trade
            and prev_close is not None
            and prev_vwap is not None
            and self._ema.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._macd_signal.initialized
            and self._adx.initialized
            and self._vol_sma.initialized
            and self._vwap > 0.0
        ):
            ema_val = float(self._ema.value)
            rsi_val = float(self._rsi.value)
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            signal_line = float(self._macd_signal.value)
            adx_val = self._adx.adx
            vol_ok = volume > float(self._vol_sma.value) * float(self.config.volume_multiplier)
            session_ok = self._in_session(bar)
            if session_ok and vol_ok and adx_val > float(self.config.adx_threshold):
                if (
                    _crossed_over(prev_close, prev_vwap, close, self._vwap)
                    and close > ema_val
                    and rsi_val > float(self.config.long_rsi_min)
                    and macd_line > signal_line
                ):
                    long_sig = True
                if (
                    _crossed_under(prev_close, prev_vwap, close, self._vwap)
                    and close < ema_val
                    and rsi_val < float(self.config.short_rsi_max)
                    and macd_line < signal_line
                ):
                    short_sig = True

        self._prev_close = close
        self._prev_vwap = self._vwap
        return long_sig, short_sig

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
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity is not None else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional is not None else None)
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "actual_notional": minimums.actual_notional, "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError): emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._adx.reset()
        self._vol_sma.reset()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._vwap = 0.0
        self._prev_close = None
        self._prev_vwap = None
        self._clear_brackets()
