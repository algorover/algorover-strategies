from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tsi-cci-hull-trend"


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


def _mean_abs_dev(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    mean = sum(window) / period
    return sum(abs(value - mean) for value in window) / period


class TsiCciHullTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tsi_long: PositiveInt = 50
    tsi_short: PositiveInt = 50
    tsi_signal: PositiveInt = 25
    cci_period: PositiveInt = 25
    hull_period: PositiveInt = 25
    use_open: bool = True
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class TsiCciHullTrend(Strategy):
    """FMZ TSI + CCI + Hull trend port on open-sourced price.

    TSI uses double EMA smoothing of price change; signal line is EMA(125) of
    TSI*5 compared against its two-bar lag. CCI is close/open sourced with a
    Hull-style ``n1`` mean and Pine ``dev`` denominator. Hull filter uses
    ``wma(2*wma(n1,p/2)-wma(n1,p), sqrt(p))``. Entries reverse net direction
    same-bar when the opposite composite condition fires.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: TsiCciHullTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        signal_len = config.tsi_signal * 5
        self._pc_smooth1 = ExponentialMovingAverage(config.tsi_long)
        self._pc_smooth2 = ExponentialMovingAverage(config.tsi_short)
        self._abs_smooth1 = ExponentialMovingAverage(config.tsi_long)
        self._abs_smooth2 = ExponentialMovingAverage(config.tsi_short)
        self._tsi_signal = ExponentialMovingAverage(signal_len)
        history = max(config.cci_period * 3, signal_len + 5)
        self._prices: deque[float] = deque(maxlen=history)
        self._diff_hist: deque[float] = deque(maxlen=history)
        self._n1_values: deque[float] = deque(maxlen=history)
        self._hull_raw_hist: deque[float] = deque(maxlen=history)
        self._tsi_signal_hist: deque[float] = deque(maxlen=4)
        self._cci_hist: deque[float] = deque(maxlen=4)
        self._prev_price: float | None = None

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        side = None
        if signals["long"] and self.config.allow_long:
            side = None if is_long else OrderSide.BUY
        elif signals["short"] and self.config.allow_short:
            side = None if is_short else OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        long_signal, short_signal = self._update(bar)
        return {"long": long_signal, "short": short_signal, "exit_long": False, "exit_short": False}

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        price = bar.open.as_double() if self.config.use_open else bar.close.as_double()
        prev_price = self._prev_price
        self._prices.append(price)
        self._prev_price = price
        if prev_price is None:
            return False, False
        pc = price - prev_price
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
        scaled = tsi_value * 5.0
        self._tsi_signal.update_raw(scaled)
        if not self._tsi_signal.initialized:
            return False, False
        tsi1 = self._tsi_signal.value
        self._tsi_signal_hist.append(tsi1)
        tsi2 = self._tsi_signal_hist[-3] if len(self._tsi_signal_hist) >= 3 else None
        period = self.config.cci_period
        half = max(1, round(period / 2))
        sqrt_p = max(1, round(math.sqrt(period)))
        n2ma = _wma(self._prices, half)
        nma = _wma(self._prices, period)
        if n2ma is None or nma is None:
            return False, False
        diff = n2ma - nma
        self._diff_hist.append(diff)
        n1 = _wma(self._diff_hist, sqrt_p)
        if n1 is None:
            return False, False
        self._n1_values.append(n1)
        mad = _mean_abs_dev(self._prices, period)
        if mad is None or mad == 0.0:
            return False, False
        cci = (price - n1) / (0.015 * mad)
        prev_cci = self._cci_hist[-1] if self._cci_hist else None
        prev_n1 = self._n1_values[-2] if len(self._n1_values) >= 2 else None
        self._cci_hist.append(cci)
        hull_half = max(1, round(self.config.hull_period / 2))
        hull_sqrt = max(1, round(math.sqrt(self.config.hull_period)))
        wma_n1_half = _wma(self._n1_values, hull_half)
        wma_n1_full = _wma(self._n1_values, self.config.hull_period)
        if wma_n1_half is None or wma_n1_full is None:
            return False, False
        hull_raw = 2.0 * wma_n1_half - wma_n1_full
        self._hull_raw_hist.append(hull_raw)
        hull_smoothed = _wma(self._hull_raw_hist, hull_sqrt)
        if hull_smoothed is None or tsi2 is None or prev_cci is None or prev_n1 is None:
            return False, False
        long_base = tsi1 > tsi2 and hull_smoothed < price and cci > 0.0
        short_base = tsi1 < tsi2 and hull_smoothed > price and cci < 0.0
        long_signal = long_base and cci > prev_cci and n1 > prev_n1
        short_signal = short_base and cci < prev_cci and n1 < prev_n1
        return long_signal, short_signal

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pc_smooth1.reset()
        self._pc_smooth2.reset()
        self._abs_smooth1.reset()
        self._abs_smooth2.reset()
        self._tsi_signal.reset()
        self._prices.clear()
        self._diff_hist.clear()
        self._n1_values.clear()
        self._hull_raw_hist.clear()
        self._tsi_signal_hist.clear()
        self._cci_hist.clear()
        self._prev_price = None
        self._exit_pending = False
        self._deferred_entry = None
