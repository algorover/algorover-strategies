from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbFiboEmaMacdRsiAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 9
    ema_slow: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_long_max: PositiveFloat = 55.0
    rsi_short_min: PositiveFloat = 45.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    fib_lookback: PositiveInt = 100
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 120


class BbFiboEmaMacdRsiAtrBracketFlip(Strategy):
    """Fibonacci zone entries with EMA stack, MACD, RSI, and ATR brackets.

    FMZ index 3987 (Multi-Indicator-Trend-Momentum-Trading-Strategy-An-Optimized-
    Quantitative-Trading-System-Based-on-Bollinger-Bands-Fibonacci-and-ATR.md).
    Long when RSI below 55, MACD above signal, fast EMA above slow, close between
    Fib 0.382–0.618. Short on mirrored legs in 0.618–0.786 zone. ATR stop 1.5x and
    target 3x at entry. Bollinger bands are plot-only in Pine and omitted here.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbFiboEmaMacdRsiAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast >= config.ema_slow:
            raise ValueError("ema_fast must be less than ema_slow")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._highs: deque[float] = deque(maxlen=int(config.fib_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.fib_lookback))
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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (is_long or is_short) and self._bracket_hit(long=is_long, high=high, low=low):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long = is_short = False
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending() or not self._atr.initialized:
            return
        long_sig, short_sig = signals
        atr = float(self._atr.value)
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_price = close - atr * float(self.config.stop_atr_mult)
            self._take_profit_price = close + atr * float(self.config.take_profit_atr_mult)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_price = close + atr * float(self.config.stop_atr_mult)
            self._take_profit_price = close - atr * float(self.config.take_profit_atr_mult)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        if len(self._highs) < self._highs.maxlen or len(self._lows) < self._lows.maxlen:
            return None
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._macd_signal.initialized
            and self._rsi.initialized
        ):
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        span = highest - lowest
        fib_382 = lowest + span * 0.382
        fib_618 = lowest + span * 0.618
        fib_786 = lowest + span * 0.786
        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        rsi_val = float(self._rsi.value) * 100.0
        long_sig = (
            rsi_val < float(self.config.rsi_long_max)
            and macd_line > signal_line
            and ema_fast > ema_slow
            and fib_382 <= close <= fib_618
        )
        short_sig = (
            rsi_val > float(self.config.rsi_short_min)
            and macd_line < signal_line
            and ema_fast < ema_slow
            and fib_618 <= close <= fib_786
        )
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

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
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-fibo-ema-macd-rsi-atr-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-fibo-ema-macd-rsi-atr-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._clear_brackets()
