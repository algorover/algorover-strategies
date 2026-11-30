from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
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

STRATEGY_SLUG = "supertrend-rvs-crossover-long"


def _rvs(value: float) -> float:
    exp_term = math.exp(2.0 * value)
    return (exp_term - 1.0) / (exp_term + 1.0)


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        denominator = self.period * (self.period + 1) / 2
        return sum(weight * val for weight, val in enumerate(self.values, 1)) / denominator

    def update_raw(self, value: float) -> None:
        self.values.append(value)


class _Hlc3Supertrend:
    """Classic FMZ hlc3 SuperTrend from index 5335 Pine."""

    def __init__(self, factor: float, atr_period: int) -> None:
        self._factor = factor
        self._atr = AverageTrueRange(atr_period, ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1
        self.tsl: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        hlc3 = (high + low + close) / 3.0
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            self._prev_close = close
            return None
        atr = float(self._atr.value)
        up = hlc3 - self._factor * atr
        down = hlc3 + self._factor * atr
        prev_close = self._prev_close
        prev_trend_up = self.trend_up
        prev_trend_down = self.trend_down
        if prev_close is not None and prev_trend_up is not None and prev_close > prev_trend_up:
            self.trend_up = max(up, prev_trend_up)
        else:
            self.trend_up = up
        if prev_close is not None and prev_trend_down is not None and prev_close < prev_trend_down:
            self.trend_down = min(down, prev_trend_down)
        else:
            self.trend_down = down
        if prev_trend_down is not None and prev_close is not None:
            if prev_close > prev_trend_down:
                self.trend = 1
            elif prev_trend_up is not None and prev_close < prev_trend_up:
                self.trend = -1
        self.tsl = self.trend_up if self.trend == 1 else self.trend_down
        self._prev_close = close
        return self.tsl


class SupertrendRvsCrossoverLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    supertrend_factor: PositiveFloat = 2.0
    supertrend_atr_period: PositiveInt = 10
    rsi_length: PositiveInt = 14
    wma_length: PositiveInt = 5
    buy_rvs_level: float = -0.8
    sell_rvs_ceiling: float = 0.8
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendRvsCrossoverLong(Strategy):
    """RVS-smoothed RSI long with SuperTrend line crossover entry.

    FMZ index 5335 (Super-Trend-Reverse-Strategy.md). Long on ``RVS_RSI < -0.8``
    and ``crossover(close, Tsl)``; ``strategy.close`` on ``RVS_RSI > threshold1``.
    Pine calendar inputs omitted. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces ``notional_fraction``). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar's
    low breaches the percentage from the actual average entry price (rebuilt from the cache
    after a restart), then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: SupertrendRvsCrossoverLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        self._supertrend = _Hlc3Supertrend(
            float(config.supertrend_factor),
            int(config.supertrend_atr_period),
        )
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._wma = _WeightedMovingAverage(int(config.wma_length))
        self._prev_close: float | None = None
        self._prev_tsl: float | None = None
        self._prev_rvs: float | None = None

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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal = signals
        close = bar.close.as_double()
        if buy_signal and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell_signal and is_long:
            self.cancel_all_orders(trade_id)
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        tsl = self._supertrend.update(high, low, close)
        self._rsi.update_raw(close)
        if tsl is None or not self._rsi.initialized:
            self._prev_close = close
            self._prev_tsl = tsl
            return None
        raw_rsi = 0.1 * (float(self._rsi.value) * 100.0 - 50.0)
        self._wma.update_raw(raw_rsi)
        if not self._wma.initialized:
            self._prev_close = close
            self._prev_tsl = tsl
            return None
        rvs_rsi = _rvs(float(self._wma.value))
        threshold1 = 1.0 if rvs_rsi < float(self.config.sell_rvs_ceiling) else 0.0
        rsi_buy = rvs_rsi < float(self.config.buy_rvs_level)
        rsi_sell = rvs_rsi > threshold1
        buy_signal = sell_signal = False
        if trade and self._prev_close is not None and self._prev_tsl is not None:
            crossed_over = self._prev_close <= self._prev_tsl and close > tsl
            crossed_under = self._prev_close >= self._prev_tsl and close < tsl
            buy_signal = rsi_buy and crossed_over
            sell_signal = rsi_sell and crossed_under
        self._prev_close = close
        self._prev_tsl = tsl
        self._prev_rvs = rvs_rsi
        if not trade:
            return None
        return buy_signal, sell_signal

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

    def _position_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._position_avg()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
