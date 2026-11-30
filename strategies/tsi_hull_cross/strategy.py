from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tsi-hull-cross"


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


class TsiHullCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tsi_long: PositiveInt = 35
    tsi_short: PositiveInt = 35
    signal_length: PositiveInt = 6
    hull_period: PositiveInt = 2
    vwma_period: PositiveInt = 2
    target_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 20.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 40


class TsiHullCross(Strategy):
    """FMZ TSI / Hull / VWMA composite trend entries with percent PnL exits.

    Pine uses ohlc4 price, double-smoothed TSI versus EMA(signal), Hull diff
    ``n1/n2`` momentum with VWMA confirmation, and three-bar ohlc4 candle
    direction. Dollar ``strategy.close_all`` thresholds become percent of entry.
    Same-bar flips when the opposite composite entry fires.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    The source percent stop latches reduce-only closes until flat; a position without a
    strategy position record after restart is closed the same way.
    """

    def __init__(self, config: TsiHullCrossConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        self._pc_smooth1 = ExponentialMovingAverage(config.tsi_long)
        self._pc_smooth2 = ExponentialMovingAverage(config.tsi_short)
        self._abs_smooth1 = ExponentialMovingAverage(config.tsi_long)
        self._abs_smooth2 = ExponentialMovingAverage(config.tsi_short)
        self._tsi_signal = ExponentialMovingAverage(config.signal_length)
        history = max(config.tsi_long * 2, config.vwma_period * 4, 10)
        self._ohlc4_hist: deque[float] = deque(maxlen=history)
        self._diff_hist: deque[float] = deque(maxlen=history)
        self._n1_hist: deque[float] = deque(maxlen=history)
        self._n2_hist: deque[float] = deque(maxlen=history)
        self._vwma_num: deque[float] = deque(maxlen=history)
        self._vwma_den: deque[float] = deque(maxlen=history)
        self._prev_price: float | None = None
        self._entry_price = 0.0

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_signal, short_signal = self._update(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None or entry <= 0.0:
                # Restart without a strategy position record: exit rather than hold unprotected.
                self._latch_exit(True)
                return
            pnl_pct = (
                (close - entry) / entry * 100.0
                if is_long
                else (entry - close) / entry * 100.0
            )
            if pnl_pct >= float(self.config.target_profit_pct):
                self._flatten()
                return
            if pnl_pct <= -float(self.config.stop_loss_pct):
                self._latch_exit(True)
                return
        price = close
        side = None
        if long_signal and self.config.allow_long:
            if not is_long:
                side = OrderSide.BUY
        elif short_signal and self.config.allow_short:
            if not is_short:
                side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        volume = float(bar.volume)
        self._ohlc4_hist.append(ohlc4)
        self._vwma_num.append(ohlc4 * volume)
        self._vwma_den.append(volume)
        prev_price = self._prev_price
        self._prev_price = ohlc4
        if prev_price is None or len(self._ohlc4_hist) < 4:
            return False, False
        pc = ohlc4 - prev_price
        self._pc_smooth1.update_raw(pc)
        if self._pc_smooth1.initialized:
            self._pc_smooth2.update_raw(self._pc_smooth1.value)
        self._abs_smooth1.update_raw(abs(pc))
        if self._abs_smooth1.initialized:
            self._abs_smooth2.update_raw(self._abs_smooth1.value)
        if not self._pc_smooth2.initialized or not self._abs_smooth2.initialized:
            return False, False
        denom = self._abs_smooth2.value
        tsi_value = 0.0 if denom == 0.0 else 100.0 * self._pc_smooth2.value / denom
        self._tsi_signal.update_raw(tsi_value)
        if not self._tsi_signal.initialized:
            return False, False
        keh = self.config.hull_period
        half = max(1, round(keh / 2))
        sqrt_keh = max(1, round(math.sqrt(keh)))
        n2ma = _wma(self._ohlc4_hist, half)
        nma = _wma(self._ohlc4_hist, keh)
        if n2ma is None or nma is None:
            return False, False
        diff = n2ma - nma
        self._diff_hist.append(diff)
        n1 = _wma(self._diff_hist, sqrt_keh)
        prev_ohlc4 = list(self._ohlc4_hist)
        if len(prev_ohlc4) < 2:
            return False, False
        lag_hist = deque(prev_ohlc4[:-1], maxlen=len(prev_ohlc4))
        n2ma1 = _wma(lag_hist, half)
        nma1 = _wma(lag_hist, keh)
        if n1 is None or n2ma1 is None or nma1 is None:
            return False, False
        diff1 = n2ma1 - nma1
        diff_hist_lag = deque(list(self._diff_hist)[:-1], maxlen=len(self._diff_hist))
        n2 = _wma(diff_hist_lag, sqrt_keh)
        n2_prev = self._n2_hist[-1] if self._n2_hist else None
        self._n1_hist.append(n1)
        if n2 is not None:
            self._n2_hist.append(n2)
        vwma = self._vwma(self.config.vwma_period)
        vwma2 = self._vwma(self.config.vwma_period * 2)
        if vwma is None or vwma2 is None or n2 is None or n2_prev is None:
            return False, False
        hull_buy = n1 > n2 and n1 > n2_prev and vwma > vwma2
        hull_sell = n1 < n2 and n1 < n2_prev and vwma < vwma2
        ohlc = list(self._ohlc4_hist)
        candle_buy = ohlc[-1] > ohlc[-2] and ohlc[-1] > ohlc[-3] and ohlc[-1] > ohlc[-4]
        candle_sell = ohlc[-1] < ohlc[-2] and ohlc[-1] < ohlc[-3] and ohlc[-1] < ohlc[-4]
        long_signal = tsi_value > self._tsi_signal.value and candle_buy and hull_buy
        short_signal = tsi_value < self._tsi_signal.value and candle_sell and hull_sell
        return long_signal, short_signal

    def _vwma(self, period: int) -> float | None:
        if len(self._vwma_num) < period:
            return None
        num = sum(list(self._vwma_num)[-period:])
        den = sum(list(self._vwma_den)[-period:])
        if den == 0.0:
            return None
        return num / den

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0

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
        self._entry_price = price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._pc_smooth1.reset()
        self._pc_smooth2.reset()
        self._abs_smooth1.reset()
        self._abs_smooth2.reset()
        self._tsi_signal.reset()
        self._ohlc4_hist.clear()
        self._diff_hist.clear()
        self._n1_hist.clear()
        self._n2_hist.clear()
        self._vwma_num.clear()
        self._vwma_den.clear()
        self._prev_price = None
        self._entry_price = 0.0
