from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-momentum-atr-stop-long"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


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


class _MacdSmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = deque(maxlen=fast)
        self._slow = deque(maxlen=slow)
        self._macd_hist: deque[float] = deque(maxlen=signal)
        self.macd = 0.0
        self.signal = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._prev_macd = self.macd
        self._prev_signal = self.signal
        self._fast.append(close)
        self._slow.append(close)
        if len(self._fast) < self._fast.maxlen or len(self._slow) < self._slow.maxlen:
            return
        fast_ma = sum(self._fast) / len(self._fast)
        slow_ma = sum(self._slow) / len(self._slow)
        self.macd = fast_ma - slow_ma
        self._macd_hist.append(self.macd)
        if len(self._macd_hist) < self._macd_hist.maxlen:
            return
        self.signal = sum(self._macd_hist) / len(self._macd_hist)
        self.initialized = True

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_macd, self._prev_signal, self.macd, self.signal)

    def bearish_cross(self) -> bool:
        return _crossed_under(self._prev_macd, self._prev_signal, self.macd, self.signal)


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class MultiIndicatorMomentumAtrStopLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 7
    ema_long_length: PositiveInt = 14
    rsi_length: PositiveInt = 7
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    stop_loss_atr_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiIndicatorMomentumAtrStopLong(Strategy):
    """EMA trend momentum entries with ATR stop and multi-indicator exits.

    FMZ index 3915 (Multi-Indicator-Dynamic-Stop-Loss-Momentum-Trend-Trading-Strategy.md).
    Long when short EMA above long EMA and RSI oversold, MACD bullish cross, or
    close at lower Bollinger. Close on bearish EMA stack plus RSI/MACD/upper BB.
    Entry stop anchored at bar low minus ATR multiple per Pine. Source 1h bars.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source ATR stop (entry-bar low minus
    ``stop_loss_atr_mult`` x ATR) is kept and latches a reduce-only close until flat with
    nothing pending. After a restart the entry ATR stop is unknown, so an open long without
    stop state (or without a strategy position record) is closed rather than held.
    """

    def __init__(self, config: MultiIndicatorMomentumAtrStopLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short: float | None = None
        self._ema_long: float | None = None
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _MacdSmaSignal(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._vol_stop = 0.0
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
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if self._exit_pending or (is_long and self._stop_hit(low)):
            if self._latch_exit(is_long):
                return
            self._vol_stop = 0.0
            is_long = False
        if signals is None:
            return
        buy_sig, sell_sig = signals
        if sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0
            return
        if buy_sig and not is_long and not self._has_pending():
            atr_val = self._atr.value
            if atr_val is None:
                return
            self._vol_stop = low - float(self.config.stop_loss_atr_mult) * atr_val
            if not self._enter(OrderSide.BUY, bar.close.as_double()):
                self._vol_stop = 0.0

    def _stop_hit(self, low: float) -> bool:
        if not self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        # After a restart the entry ATR stop is unknown: close rather than hold unprotected.
        return self._vol_stop <= 0.0 or low <= self._vol_stop

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _bb_lower_upper(self) -> tuple[float, float] | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        if deviation <= 1e-5:
            deviation = 1e-5
        std = float(self.config.bb_std_dev)
        upper = basis + std * deviation
        lower = basis - std * deviation
        return lower, upper

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_short = _ema_next(self._ema_short, close, int(self.config.ema_short_length))
        self._ema_long = _ema_next(self._ema_long, close, int(self.config.ema_long_length))
        self._rsi.update(close)
        self._macd.update(close)
        self._closes.append(close)
        self._atr.update(high, low, close)
        if not (
            self._ema_short is not None
            and self._ema_long is not None
            and self._rsi.initialized
            and self._macd.initialized
        ):
            return None
        bands = self._bb_lower_upper()
        if bands is None:
            return None
        lower, upper = bands
        ema_bull = self._ema_short > self._ema_long
        ema_bear = self._ema_short < self._ema_long
        rsi_val = self._rsi.value
        buy_sig = ema_bull and (
            rsi_val < float(self.config.rsi_oversold)
            or self._macd.bullish_cross()
            or close <= lower
        )
        sell_sig = ema_bear and (
            rsi_val > float(self.config.rsi_overbought)
            or self._macd.bearish_cross()
            or close >= upper
        )
        if not trade:
            return buy_sig, sell_sig
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._ema_short = self._ema_long = None
        self._closes.clear()
        self._vol_stop = 0.0
        self._exit_pending = False
