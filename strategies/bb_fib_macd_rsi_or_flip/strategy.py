from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbFibMacdRsiOrFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    fib_lookback: PositiveInt = 50
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class BbFibMacdRsiOrFlip(Strategy):
    """OR-combined BB, Fibonacci zone, MACD cross, and RSI level entries with max-profit exits.

    FMZ index 3930 (Multi-Indicator-Synergistic-Trading-Strategy-with-Bollinger-Bands-Fibonacci-MACD-and-RSI.md).
    Long when any of BB lower cross, Fib 0–23.6% zone, MACD bullish cross, or RSI oversold;
    short on mirrored legs. Exit tracks max high since entry for bracket levels from that peak.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbFibMacdRsiOrFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb_closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._highs: deque[float] = deque(maxlen=int(config.fib_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.fib_lookback))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_lower_bb: float | None = None
        self._prev_upper_bb: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._max_profit_price = 0.0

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

        if is_long or is_short:
            if self._max_profit_price <= 0.0:
                self._max_profit_price = close
            else:
                self._max_profit_price = max(self._max_profit_price, high)
            tp_frac = float(self.config.take_profit_pct) / 100.0
            sl_frac = float(self.config.stop_loss_pct) / 100.0
            take_level = self._max_profit_price * (1.0 + tp_frac)
            stop_level = self._max_profit_price * (1.0 - sl_frac)
            if is_long and (close >= take_level or close <= stop_level):
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = is_short = False
                self._max_profit_price = 0.0
            elif is_short and (close <= take_level or close >= stop_level):
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = is_short = False
                self._max_profit_price = 0.0

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._max_profit_price = close
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._max_profit_price = close
            self._enter(OrderSide.SELL, close)

    def _bb_bands(self) -> tuple[float, float, float] | None:
        if len(self._bb_closes) < self._bb_closes.maxlen:
            return None
        values = list(self._bb_closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        std = float(self.config.bb_std_dev)
        return basis - std * deviation, basis, basis + std * deviation

    def _fib_levels(self) -> tuple[float, float, float] | None:
        if len(self._highs) < self._highs.maxlen or len(self._lows) < self._lows.maxlen:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        span = highest - lowest
        fib_0 = lowest
        fib_23 = lowest + 0.236 * span
        fib_61 = lowest + 0.618 * span
        fib_100 = highest
        return fib_0, fib_23, fib_61, fib_100

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._bb_closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        bands = self._bb_bands()
        fib = self._fib_levels()
        if bands is None or fib is None:
            return None
        if not (
            self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi.initialized
        ):
            return None
        lower_bb, _, upper_bb = bands
        fib_0, fib_23, fib_61, fib_100 = fib
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        rsi_val = float(self._rsi.value) * 100.0

        long_bb = False
        short_bb = False
        if self._prev_close is not None and self._prev_lower_bb is not None and self._prev_upper_bb is not None:
            long_bb = _crossed_over(self._prev_close, self._prev_lower_bb, close, lower_bb)
            short_bb = _crossed_under(self._prev_close, self._prev_upper_bb, close, upper_bb)

        long_fib = close <= fib_23 and close >= fib_0
        short_fib = close >= fib_61 and close <= fib_100

        long_macd = False
        short_macd = False
        if self._prev_macd is not None and self._prev_signal is not None:
            long_macd = _crossed_over(self._prev_macd, self._prev_signal, macd_line, signal_line)
            short_macd = _crossed_under(self._prev_macd, self._prev_signal, macd_line, signal_line)

        long_rsi = rsi_val < float(self.config.rsi_oversold)
        short_rsi = rsi_val > float(self.config.rsi_overbought)

        long_sig = long_bb or long_fib or long_macd or long_rsi
        short_sig = short_bb or short_fib or short_macd or short_rsi

        self._prev_close = close
        self._prev_lower_bb = lower_bb
        self._prev_upper_bb = upper_bb
        self._prev_macd = macd_line
        self._prev_signal = signal_line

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
        if quantity is not None:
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
            emit_order_sizing_rejection(strategy_slug='bb-fib-macd-rsi-or-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-fib-macd-rsi-or-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bb_closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_lower_bb = None
        self._prev_upper_bb = None
        self._prev_macd = None
        self._prev_signal = None
        self._max_profit_price = 0.0
