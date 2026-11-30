from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
    AverageTrueRange,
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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._seed.append(src)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _DmiAdx:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self.adx = 0.0
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._ready = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_close is None:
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
        plus_di = 100.0 * plus_r / trur if trur else 0.0
        minus_di = 100.0 * minus_r / trur if trur else 0.0
        denom = plus_di + minus_di
        dx = 100.0 * abs(plus_di - minus_di) / (denom if denom else 1.0)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = adx_r
        self._ready = True

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self.adx = 0.0
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._ready = False


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0
        self._ready = False

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not (self._fast.initialized and self._slow.initialized):
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)
            self._ready = True

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.line = 0.0
        self.signal = 0.0
        self._ready = False


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class AdxTrendBbRangeDualBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_fast: PositiveInt = 50
    sma_slow: PositiveInt = 200
    dmi_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_trend_mid: PositiveFloat = 50.0
    rsi_range_long: PositiveFloat = 40.0
    rsi_range_short: PositiveFloat = 60.0
    atr_length: PositiveInt = 14
    stop_loss_mult: PositiveFloat = 1.5
    take_profit_mult: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AdxTrendBbRangeDualBracketFlip(Strategy):
    """ADX regime switch between SMA/MACD trend crosses and BB range crosses.

    FMZ index 5264 (自适应趋势跟踪与区间交易的双重策略系统-Adaptive-Dual-Strategy-System-for-Trend-Following-and-Range-Trading.md).
    ADX>25: SMA50/200 cross with RSI>50 and MACD above signal (mirror short).
    ADX<=25: close crossing BB bands with RSI extremes. ATR bracket at entry
    (1.5x stop, 3x take profit). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Nautilus RSI is 0-1; Pine thresholds use literal 50/40/60 divided by 100.
    """

    def __init__(self, config: AdxTrendBbRangeDualBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma50 = SimpleMovingAverage(int(config.sma_fast))
        self._sma200 = SimpleMovingAverage(int(config.sma_slow))
        self._dmi = _DmiAdx(int(config.dmi_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd = _Macd(12, 26, 9)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._bb_closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_sma50: float | None = None
        self._prev_sma200: float | None = None
        self._prev_close: float | None = None
        self._prev_bb_lower: float | None = None
        self._prev_bb_upper: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._rsi_trend_mid = float(config.rsi_trend_mid) / 100.0
        self._rsi_range_long = float(config.rsi_range_long) / 100.0
        self._rsi_range_short = float(config.rsi_range_short) / 100.0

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long and self._stop_price > 0.0 and (
            low <= self._stop_price or high >= self._take_profit_price
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_brackets()
            is_long = False
        elif is_short and self._stop_price > 0.0 and (
            high >= self._stop_price or low <= self._take_profit_price
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_brackets()
            is_short = False

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
            if not is_long:
                atr = float(self._atr.value)
                self._stop_price = close - float(self.config.stop_loss_mult) * atr
                self._take_profit_price = close + float(self.config.take_profit_mult) * atr
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            if not is_short:
                atr = float(self._atr.value)
                self._stop_price = close + float(self.config.stop_loss_mult) * atr
                self._take_profit_price = close - float(self.config.take_profit_mult) * atr
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_sma50 = self._prev_sma50
        prev_sma200 = self._prev_sma200
        prev_close = self._prev_close
        prev_bb_lower = self._prev_bb_lower
        prev_bb_upper = self._prev_bb_upper

        self._sma50.update_raw(close)
        self._sma200.update_raw(close)
        self._dmi.update(high, low, close)
        self._rsi.update_raw(close)
        self._macd.update(close)
        self._atr.update_raw(high, low, close)
        self._bb_closes.append(close)

        bb_upper = bb_lower = None
        if len(self._bb_closes) >= int(self.config.bb_length):
            window = list(self._bb_closes)
            basis = sum(window) / len(window)
            variance = sum((x - basis) ** 2 for x in window) / len(window)
            dev = float(self.config.bb_mult) * sqrt(variance)
            bb_upper = basis + dev
            bb_lower = basis - dev

        long_sig = short_sig = False
        ready = (
            self._sma50.initialized
            and self._sma200.initialized
            and self._dmi.initialized
            and self._rsi.initialized
            and self._macd.initialized
            and self._atr.initialized
            and bb_upper is not None
            and bb_lower is not None
            and prev_sma50 is not None
            and prev_sma200 is not None
            and prev_close is not None
            and prev_bb_lower is not None
            and prev_bb_upper is not None
        )
        if trade and ready:
            trending = self._dmi.adx > float(self.config.adx_threshold)
            sma50 = float(self._sma50.value)
            sma200 = float(self._sma200.value)
            rsi_val = float(self._rsi.value)
            if trending:
                long_sig = (
                    _crossed_over(prev_sma50, prev_sma200, sma50, sma200)
                    and rsi_val > self._rsi_trend_mid
                    and self._macd.line > self._macd.signal
                )
                short_sig = (
                    _crossed_under(prev_sma50, prev_sma200, sma50, sma200)
                    and rsi_val < self._rsi_trend_mid
                    and self._macd.line < self._macd.signal
                )
            else:
                long_sig = (
                    _crossed_over(prev_close, prev_bb_lower, close, bb_lower)
                    and rsi_val < self._rsi_range_long
                )
                short_sig = (
                    _crossed_under(prev_close, prev_bb_upper, close, bb_upper)
                    and rsi_val > self._rsi_range_short
                )

        if self._sma50.initialized:
            self._prev_sma50 = float(self._sma50.value)
            self._prev_sma200 = float(self._sma200.value)
        self._prev_close = close
        if bb_upper is not None:
            self._prev_bb_upper = bb_upper
            self._prev_bb_lower = bb_lower
        return long_sig, short_sig

    def _reset_brackets(self) -> None:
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
            emit_order_sizing_rejection(strategy_slug="adx_trend_bb_range_dual_bracket_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="adx_trend_bb_range_dual_bracket_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma50.reset()
        self._sma200.reset()
        self._dmi.reset()
        self._rsi.reset()
        self._macd.reset()
        self._atr.reset()
        self._bb_closes.clear()
        self._prev_sma50 = None
        self._prev_sma200 = None
        self._prev_close = None
        self._prev_bb_lower = None
        self._prev_bb_upper = None
        self._reset_brackets()
