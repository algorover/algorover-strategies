from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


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


class _MacdEma:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast_a = 2.0 / (fast + 1)
        self._slow_a = 2.0 / (slow + 1)
        self._signal_a = 2.0 / (signal + 1)
        self._fast: float | None = None
        self._slow: float | None = None
        self._signal: float | None = None
        self.macd = 0.0
        self.signal = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._prev_macd = self.macd
        self._prev_signal = self.signal
        self._fast = close if self._fast is None else self._fast_a * close + (1 - self._fast_a) * self._fast
        self._slow = close if self._slow is None else self._slow_a * close + (1 - self._slow_a) * self._slow
        if self._fast is None or self._slow is None:
            return
        self.macd = self._fast - self._slow
        if self._signal is None:
            self._signal = self.macd
            return
        self._signal = self._signal_a * self.macd + (1 - self._signal_a) * self._signal
        self.signal = self._signal
        self.initialized = True

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_macd, self._prev_signal, self.macd, self.signal)


class _StochSmaCross:
    def __init__(self, length: int, smooth: int) -> None:
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self.value = 50.0
        self._prev_value = 50.0
        self._sma = SimpleMovingAverage(smooth)
        self.sma = 50.0
        self._prev_sma = 50.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) < self._highs.maxlen:
            return
        hh = max(self._highs)
        ll = min(self._lows)
        raw = 50.0 if hh == ll else 100.0 * (close - ll) / (hh - ll)
        self._prev_value = self.value
        self.value = raw
        self._prev_sma = self.sma
        self._sma.update_raw(self.value)
        if not self._sma.initialized:
            return
        self.sma = float(self._sma.value)
        self.initialized = True

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_value, self._prev_sma, self.value, self.sma)


STRATEGY_SLUG = "rsi-macd-stoch-ma50-bracket-long"


class RsiMacdStochMa50BracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_rsi: bool = True
    use_macd: bool = True
    use_stoch: bool = True
    rsi_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stoch_length: PositiveInt = 14
    stoch_smooth: PositiveInt = 14
    trend_ma_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 0.015
    take_profit_pct: PositiveFloat = 0.03
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMacdStochMa50BracketLong(Strategy):
    """RSI, MACD, and Stochastic crossover long with SMA50 filter and percent brackets.

    FMZ index 4328 (Multi-Indicator-Divergence-Trading-System-with-Advanced-Risk-Management.md).
    Long when all enabled indicators show bullish crosses and close > SMA50. Exit via
    percent stop-loss and take-profit from entry; Pine tick trailing stop omitted on
    perp (sub-tick vs price). Bearish plot signals are display-only. Source 1h bars.
    Changelog 2026-08-19: RSI/Stoch crosses use pre-update values; Stoch is ta.stoch+SMA.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the entry-close
    stop/take-profit is kept, rebuilt from the actual average entry after a restart (a net
    position without a strategy position record is closed), and exits latch reduce-only
    until flat with nothing pending.
    """

    def __init__(self, config: RsiMacdStochMa50BracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction in [0.0001, 1)")
        if config.take_profit_pct < 0.0001:
            raise ValueError("take_profit_pct must be at least 0.0001")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_sma = SimpleMovingAverage(int(config.rsi_length))
        self._macd = _MacdEma(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._stoch = _StochSmaCross(int(config.stoch_length), int(config.stoch_smooth))
        self._trend_ma = SimpleMovingAverage(int(config.trend_ma_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
        exit_hit = False
        if is_long:
            if self._stop_price <= 0.0 and not self._rebuild_levels():
                exit_hit = True
            elif self._stop_price > 0.0 and low <= self._stop_price:
                exit_hit = True
            elif self._take_profit_price > 0.0 and high >= self._take_profit_price:
                exit_hit = True
        if self._exit_pending or exit_hit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(is_long):
                self._advance(bar, trade=False)
                return
            is_long = False
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        buy_sig, = signals
        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)
            self._stop_price = close * (1.0 - float(self.config.stop_loss_pct))
            self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_rsi = self._rsi.value
        prev_rsi_sma = (
            float(self._rsi_sma.value)
            if self._rsi_sma.initialized
            else prev_rsi
        )
        self._rsi.update(close)
        self._rsi_sma.update_raw(self._rsi.value)
        self._macd.update(close)
        self._stoch.update(high, low, close)
        self._trend_ma.update_raw(close)
        if not (
            self._rsi.initialized
            and self._rsi_sma.initialized
            and self._macd.initialized
            and self._stoch.initialized
            and self._trend_ma.initialized
        ):
            return None
        rsi_bull = _crossed_over(
            prev_rsi,
            prev_rsi_sma,
            self._rsi.value,
            float(self._rsi_sma.value),
        )
        macd_bull = self._macd.bullish_cross()
        stoch_bull = self._stoch.bullish_cross()
        buy = (
            (not self.config.use_rsi or rsi_bull)
            and (not self.config.use_macd or macd_bull)
            and (not self.config.use_stoch or stoch_bull)
            and close > float(self._trend_ma.value)
        )
        if not trade:
            return (buy,)
        return (buy,)

    def _rebuild_levels(self) -> bool:
        """Restart path: rebuild stop/take-profit from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct))
        self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct))
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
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
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._rsi_sma.reset()
        self._macd = _MacdEma(
            int(self.config.macd_fast_length),
            int(self.config.macd_slow_length),
            int(self.config.macd_signal_length),
        )
        self._stoch = _StochSmaCross(int(self.config.stoch_length), int(self.config.stoch_smooth))
        self._trend_ma.reset()
        self._stop_price = self._take_profit_price = 0.0
        self._exit_pending = False
