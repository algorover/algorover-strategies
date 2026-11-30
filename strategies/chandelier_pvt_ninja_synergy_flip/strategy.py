from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class ChandelierPvtNinjaSynergyFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 22
    atr_multiplier: PositiveFloat = 3.0
    ema_length: PositiveInt = 200
    pvt_signal_length: PositiveInt = 21
    ninja_fast_length: PositiveInt = 3
    ninja_slow_length: PositiveInt = 13
    ninja_signal_length: PositiveInt = 24
    warmup_days: PositiveInt = 90
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0



class ChandelierPvtNinjaSynergyFlip(Strategy):
    """Chandelier exit with PVT or Ninja confirmation and ATR stops.

    FMZ index 3934 (Multi-Indicator-Synergistic-Trend-Following-Strategy-with-Dynamic-Stop-Loss-System.md).
    Long when Chandelier buy flip above EMA200 with PVT or Ninja cross up; short is symmetric.
    Bracket stop at bar low/high ± ATR multiple on entry. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``. Review 2026-08-18: Chandelier stop uses rolling
    ``atr_length`` high/low window, not full deque history.
    """

    def __init__(self, config: ChandelierPvtNinjaSynergyFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        cap = max(int(config.ema_length), int(config.atr_length)) + 5
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._atr = _WilderAtr(int(config.atr_length))
        self._ema200: float | None = None
        self._dir = 1
        self._prev_dir = 1
        self._pvt = 0.0
        self._pvt_signal: float | None = None
        self._prev_pvt = 0.0
        self._prev_pvt_signal: float | None = None
        self._ninja_fast: float | None = None
        self._ninja_slow: float | None = None
        self._ninja_osc = 0.0
        self._ninja_signal: float | None = None
        self._prev_ninja_osc = 0.0
        self._prev_ninja_signal: float | None = None
        self._prev_close: float | None = None
        self._vol_stop = 0.0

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
        if is_long and self._vol_stop > 0.0 and low <= self._vol_stop:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0
            is_long = False
        if is_short and self._vol_stop > 0.0 and high >= self._vol_stop:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0
            is_short = False
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        buy_sig, sell_sig = signals
        atr_scaled = self._atr.value
        if atr_scaled is not None:
            atr_scaled *= float(self.config.atr_multiplier)
        if buy_sig and not is_long and not self._has_pending():
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if atr_scaled is not None:
                self._vol_stop = low - atr_scaled
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell_sig and not is_short and not self._has_pending():
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if atr_scaled is not None:
                self._vol_stop = high + atr_scaled
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ema200 = _ema_next(self._ema200, close, int(self.config.ema_length))
        atr_base = self._atr.update(high, low, close)
        if (
            self._ema200 is None
            or atr_base is None
            or len(self._highs) < int(self.config.atr_length)
        ):
            return None

        atr_len = int(self.config.atr_length)
        atr_dist = float(self.config.atr_multiplier) * atr_base
        highs_window = list(self._highs)[-atr_len:]
        lows_window = list(self._lows)[-atr_len:]
        long_stop = max(highs_window) - atr_dist
        short_stop = min(lows_window) + atr_dist
        self._prev_dir = self._dir
        if close > short_stop:
            self._dir = 1
        elif close < long_stop:
            self._dir = -1
        buy_signal = self._dir == 1 and self._prev_dir == -1
        sell_signal = self._dir == -1 and self._prev_dir == 1

        if self._prev_close is not None and self._prev_close != 0.0:
            self._pvt += (close - self._prev_close) / self._prev_close * volume
        self._prev_pvt = self._pvt
        self._pvt_signal = _ema_next(self._pvt_signal, self._pvt, int(self.config.pvt_signal_length))
        pvt_buy = False
        pvt_sell = False
        if self._prev_pvt_signal is not None and self._pvt_signal is not None:
            pvt_buy = _crossed_over(self._prev_pvt, self._prev_pvt_signal, self._pvt, self._pvt_signal)
            pvt_sell = _crossed_under(self._prev_pvt, self._prev_pvt_signal, self._pvt, self._pvt_signal)
        self._prev_pvt_signal = self._pvt_signal

        self._ninja_fast = _ema_next(self._ninja_fast, close, int(self.config.ninja_fast_length))
        self._ninja_slow = _ema_next(self._ninja_slow, close, int(self.config.ninja_slow_length))
        if self._ninja_slow is None or abs(self._ninja_slow) < 1e-12:
            self._prev_close = close
            return None
        self._prev_ninja_osc = self._ninja_osc
        self._ninja_osc = (self._ninja_fast - self._ninja_slow) / self._ninja_slow * 100.0
        self._prev_ninja_signal = self._ninja_signal
        self._ninja_signal = _ema_next(
            self._ninja_signal,
            self._ninja_osc,
            int(self.config.ninja_signal_length),
        )
        ninja_buy = False
        ninja_sell = False
        if self._prev_ninja_signal is not None and self._ninja_signal is not None:
            ninja_buy = _crossed_over(
                self._prev_ninja_osc,
                self._prev_ninja_signal,
                self._ninja_osc,
                self._ninja_signal,
            )
            ninja_sell = _crossed_under(
                self._prev_ninja_osc,
                self._prev_ninja_signal,
                self._ninja_osc,
                self._ninja_signal,
            )

        self._prev_close = close
        long_cond = buy_signal and close > self._ema200 and (pvt_buy or ninja_buy)
        short_cond = sell_signal and close < self._ema200 and (pvt_sell or ninja_sell)
        if not trade:
            return long_cond, short_cond
        return long_cond, short_cond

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
                strategy_slug="chandelier-pvt-ninja-synergy-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chandelier-pvt-ninja-synergy-flip", instrument_id=str(self.config.instrument_id),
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
        self._highs.clear()
        self._lows.clear()
        self._dir = self._prev_dir = 1
        self._vol_stop = 0.0

        return True
