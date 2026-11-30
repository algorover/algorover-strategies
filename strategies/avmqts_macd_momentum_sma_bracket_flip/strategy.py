from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class AvmqtsMacdMomentumSmaBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 8
    macd_slow: PositiveInt = 7
    macd_signal: PositiveInt = 9
    momentum_length: PositiveInt = 37
    sma_filter_length: PositiveInt = 50
    min_bars_between_trades: PositiveInt = 5
    alternate_signal: bool = True
    stop_loss_pct: PositiveFloat = 9.9
    take_profit_pct: PositiveFloat = 9.0
    warmup_days: PositiveInt = 90


class AvmqtsMacdMomentumSmaBracketFlip(Strategy):
    """MACD cross plus momentum and SMA50 filter with percent bracket exits.

    FMZ index 5247 (AVMQTS-Adaptive-Volatility-and-Momentum-Quantitative-Trading-System-AVMQTS.md).
    Long on MACD cross up with momentum > 0 and close > SMA(50); short on MACD cross down
    with momentum < 0 and close < SMA(50). Optional alternating signals and minimum bar
    spacing. Bracket take-profit 9% and stop-loss 9.9%. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: logic review; MACD/momentum/SMA50 flip + bracket OK.
    """

    def __init__(self, config: AvmqtsMacdMomentumSmaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.macd_fast))
        self._slow_ema = ExponentialMovingAverage(int(config.macd_slow))
        self._signal_ema = ExponentialMovingAverage(int(config.macd_signal))
        self._sma = SimpleMovingAverage(int(config.sma_filter_length))
        self._closes: deque[float] = deque(maxlen=int(config.momentum_length) + 1)
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._last_signal_long: bool | None = None
        self._last_trade_bar = -1
        self._bar_index = 0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long and self._stop_loss_price > 0.0:
            if low <= self._stop_loss_price or high >= self._take_profit_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        if is_short and self._stop_loss_price > 0.0:
            if high >= self._stop_loss_price or low <= self._take_profit_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._has_pending() or (not buy_sig and not sell_sig):
            return

        if buy_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            if not self.portfolio.is_net_long(trade_id):
                self._set_brackets(OrderSide.BUY, close)
                self._enter(OrderSide.BUY, close)
                self._last_signal_long = True
                self._last_trade_bar = self._bar_index
        elif sell_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            if not self.portfolio.is_net_short(trade_id):
                self._set_brackets(OrderSide.SELL, close)
                self._enter(OrderSide.SELL, close)
                self._last_signal_long = False
                self._last_trade_bar = self._bar_index

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._bar_index += 1
        self._closes.append(close)
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._sma.update_raw(close)

        if not (
            self._fast_ema.initialized
            and self._slow_ema.initialized
            and self._sma.initialized
            and len(self._closes) > int(self.config.momentum_length)
        ):
            return False, False

        macd_line = float(self._fast_ema.value) - float(self._slow_ema.value)
        self._signal_ema.update_raw(macd_line)
        if not self._signal_ema.initialized:
            return False, False

        signal_line = float(self._signal_ema.value)
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._prev_macd = macd_line
        self._prev_signal = signal_line

        if not trade or prev_macd is None or prev_signal is None:
            return False, False

        momentum = close - self._closes[0]
        sma50 = float(self._sma.value)
        time_ok = (
            self._last_trade_bar < 0
            or self._bar_index - self._last_trade_bar
            >= int(self.config.min_bars_between_trades)
        )
        macd_cross_up = _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
        macd_cross_down = _crossed_under(prev_macd, prev_signal, macd_line, signal_line)

        buy_sig = macd_cross_up and momentum > 0.0 and close > sma50 and time_ok
        sell_sig = macd_cross_down and momentum < 0.0 and close < sma50 and time_ok

        if self.config.alternate_signal:
            buy_sig = buy_sig and (
                self._last_signal_long is None or not self._last_signal_long
            )
            sell_sig = sell_sig and (
                self._last_signal_long is not None and self._last_signal_long
            )

        return buy_sig, sell_sig

    def _set_brackets(self, side: OrderSide, entry: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_loss_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_loss_price = entry * (1.0 + sl)

    def _clear_brackets(self) -> None:
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._signal_ema.reset()
        self._sma.reset()
        self._closes.clear()
        self._prev_macd = None
        self._prev_signal = None
        self._last_signal_long = None
        self._last_trade_bar = -1
        self._bar_index = 0
        self._clear_brackets()
