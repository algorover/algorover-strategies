from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "ultimate-balance-oscillator-long"


def pine_round(value: float) -> int:
    return int(math.floor(value + 0.5))


def normalize_range(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.5
    return (value - low) / (high - low)


def wilder_rma_step(prev: float | None, value: float, period: int, count: int) -> float:
    if prev is None:
        return value
    if count < period:
        return prev
    return (prev * (period - 1) + value) / period


class UltimateBalanceOscillatorLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    roc_weight: PositiveFloat = 2.0
    rsi_weight: PositiveFloat = 0.5
    cci_weight: PositiveFloat = 2.0
    williams_r_weight: PositiveFloat = 0.5
    adx_weight: PositiveFloat = 0.5
    roc_period: PositiveInt = 20
    rsi_period: PositiveInt = 14
    cci_period: PositiveInt = 20
    williams_r_period: PositiveInt = 14
    adx_period: PositiveInt = 14
    adx_di_period: PositiveInt = 14
    overbought_level: PositiveFloat = 0.75
    oversold_level: PositiveFloat = 0.25
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class UltimateBalanceOscillatorLong(Strategy):
    """Weighted normalized ROC/RSI/CCI/%R/ADX oscillator long entries.

    FMZ index 3829 (多因子均衡震荡器交易策略Ultimate-Balance-Oscillator-Trading-Strategy.md).
    Pine ``crossover(oscillator, 0.75)`` opens long; ``crossunder(oscillator, 0.25)`` closes.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; ``hlc3`` source on chart bars.
    """

    def __init__(self, config: UltimateBalanceOscillatorLongConfig) -> None:
        super().__init__(config)
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be below overbought_level")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(
            int(config.roc_period),
            int(config.rsi_period),
            int(config.cci_period),
            int(config.williams_r_period),
            int(config.adx_period),
            int(config.adx_di_period),
        ) + 5
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._hlc3: deque[float] = deque(maxlen=history)
        self._roc_hist: deque[float] = deque(maxlen=int(config.roc_period) + 1)
        self._cci_hist: deque[float] = deque(maxlen=int(config.cci_period))
        self._williams_hist: deque[float] = deque(maxlen=int(config.williams_r_period))
        self._rsi_avg_gain: float | None = None
        self._rsi_avg_loss: float | None = None
        self._rsi_count = 0
        self._tr_rma: float | None = None
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._dx_rma: float | None = None
        self._tr_count = 0
        self._adx_value: float | None = None
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_osc: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._weight_sum = (
            float(config.roc_weight)
            + float(config.rsi_weight)
            + float(config.cci_weight)
            + float(config.williams_r_weight)
            + float(config.adx_weight)
        )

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
            self._advance_signals(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._route(bar, self._advance(bar))

    def _advance(self, bar: Bar) -> int:
        """Return +1 on the entry crossover, -1 on the exit crossunder, else 0."""
        signals = self._advance_signals(bar, trade=True)
        if signals is None:
            return 0
        enter_long, exit_long = signals
        return -1 if exit_long else 1 if enter_long else 0

    def _sma(self, values: deque[float], period: int) -> float | None:
        if len(values) < period:
            return None
        window = list(values)[-period:]
        return sum(window) / period

    def _mean_abs_dev(self, values: deque[float], period: int) -> float | None:
        sma = self._sma(values, period)
        if sma is None:
            return None
        window = list(values)[-period:]
        return sum(abs(v - sma) for v in window) / period

    def _rsi_value(self) -> float | None:
        if self._rsi_avg_gain is None or self._rsi_avg_loss is None:
            return None
        if self._rsi_count < int(self.config.rsi_period):
            return None
        if self._rsi_avg_loss == 0.0:
            return 100.0
        rs = self._rsi_avg_gain / self._rsi_avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def _oscillator(self) -> float | None:
        close = self._closes[-1]
        roc_period = int(self.config.roc_period)
        if len(self._closes) <= roc_period:
            return None
        roc_value = close - self._closes[-1 - roc_period]
        self._roc_hist.append(roc_value)
        roc_low = min(self._roc_hist)
        roc_high = max(self._roc_hist)
        rsi_value = self._rsi_value()
        if rsi_value is None:
            return None
        src = self._hlc3[-1]
        cci_sma = self._sma(self._hlc3, int(self.config.cci_period))
        cci_mad = self._mean_abs_dev(self._hlc3, int(self.config.cci_period))
        if cci_sma is None or cci_mad is None or cci_mad == 0.0:
            return None
        cci_value = (src - cci_sma) / (0.015 * cci_mad)
        self._cci_hist.append(cci_value)
        wr_period = int(self.config.williams_r_period)
        highs = list(self._highs)[-wr_period:]
        lows = list(self._lows)[-wr_period:]
        hh = max(highs)
        ll = min(lows)
        if hh == ll:
            return None
        williams_r = -100.0 * (hh - close) / (hh - ll)
        self._williams_hist.append(williams_r)
        if self._adx_value is None:
            return None
        adx_value = self._adx_value
        norm_roc = normalize_range(roc_value, roc_low, roc_high)
        norm_rsi = normalize_range(rsi_value, 0.0, 100.0)
        norm_cci = normalize_range(cci_value, min(self._cci_hist), max(self._cci_hist))
        norm_wr = normalize_range(williams_r, min(self._williams_hist), max(self._williams_hist))
        norm_adx = normalize_range(adx_value, 0.0, 50.0)
        return (
            norm_roc * float(self.config.roc_weight)
            + norm_rsi * float(self.config.rsi_weight)
            + norm_cci * float(self.config.cci_weight)
            + norm_wr * float(self.config.williams_r_weight)
            + norm_adx * float(self.config.adx_weight)
        ) / self._weight_sum

    def _advance_signals(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0

        if self._prev_close is not None and self._prev_high is not None and self._prev_low is not None:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            up = high - self._prev_high
            down = self._prev_low - low
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0
            di_period = int(self.config.adx_di_period)
            adx_period = int(self.config.adx_period)
            self._tr_count += 1
            self._tr_rma = wilder_rma_step(self._tr_rma, tr, di_period, self._tr_count)
            self._plus_rma = wilder_rma_step(self._plus_rma, plus_dm, di_period, self._tr_count)
            self._minus_rma = wilder_rma_step(self._minus_rma, minus_dm, di_period, self._tr_count)
            if (
                self._tr_rma
                and self._tr_rma > 0.0
                and self._plus_rma is not None
                and self._minus_rma is not None
                and self._tr_count >= di_period
            ):
                plus = 100.0 * self._plus_rma / self._tr_rma
                minus = 100.0 * self._minus_rma / self._tr_rma
                denom = plus + minus
                dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
                dx_count = max(self._tr_count - di_period + 1, 1)
                self._dx_rma = wilder_rma_step(self._dx_rma, dx, adx_period, dx_count)
                if dx_count >= adx_period:
                    self._adx_value = self._dx_rma
            change = close - self._prev_close
            gain = max(change, 0.0)
            loss = max(-change, 0.0)
            rsi_period = int(self.config.rsi_period)
            self._rsi_count += 1
            self._rsi_avg_gain = wilder_rma_step(self._rsi_avg_gain, gain, rsi_period, self._rsi_count)
            self._rsi_avg_loss = wilder_rma_step(self._rsi_avg_loss, loss, rsi_period, self._rsi_count)

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._hlc3.append(hlc3)
        self._prev_high = high
        self._prev_low = low

        osc = self._oscillator()
        enter_long = False
        exit_long = False
        if trade and osc is not None and self._prev_osc is not None:
            enter_long = self._prev_osc <= float(self.config.overbought_level) and osc > float(
                self.config.overbought_level,
            )
            exit_long = self._prev_osc >= float(self.config.oversold_level) and osc < float(
                self.config.oversold_level,
            )
        if osc is not None:
            self._prev_osc = osc
        self._prev_close = close
        if not trade or osc is None:
            return None
        return enter_long, exit_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _route(self, bar: Bar, direction: int) -> None:
        """V3 long-only routing: exit latch, percent stop, signal exit, then entry."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long):
            return
        if is_long and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=True):
            self._latch_exit(True)
            return
        if direction == 0 or self._has_pending():
            return
        if direction < 0:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long:
            self._open(OrderSide.BUY, bar.close.as_double())

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._open(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _on_flat(self) -> None:
        """No per-position state to clear."""

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._hlc3.clear()
        self._roc_hist.clear()
        self._cci_hist.clear()
        self._williams_hist.clear()
        self._rsi_avg_gain = None
        self._rsi_avg_loss = None
        self._rsi_count = 0
        self._tr_rma = None
        self._plus_rma = None
        self._minus_rma = None
        self._dx_rma = None
        self._tr_count = 0
        self._adx_value = None
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None
        self._prev_osc = None
