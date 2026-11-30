from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _DoubleExponentialMovingAverage:
    def __init__(self, period: int) -> None:
        self._first = ExponentialMovingAverage(period)
        self._second = ExponentialMovingAverage(period)

    @property
    def initialized(self) -> bool:
        return self._first.initialized and self._second.initialized

    @property
    def value(self) -> float:
        return 2.0 * float(self._first.value) - float(self._second.value)

    def update_raw(self, value: float) -> None:
        self._first.update_raw(value)
        self._second.update_raw(float(self._first.value))

    def reset(self) -> None:
        self._first.reset()
        self._second.reset()


class _WmaTracker:
    def __init__(self, period: int) -> None:
        self.period = max(1, period)
        self._values: deque[float] = deque(maxlen=self.period)
        self.initialized = False
        self.value = 0.0

    def update(self, value: float) -> None:
        self._values.append(value)
        if len(self._values) < self.period:
            self.initialized = False
            return
        weights = range(1, self.period + 1)
        window = list(self._values)
        self.value = sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)
        self.initialized = True

    def reset(self) -> None:
        self._values.clear()
        self.initialized = False
        self.value = 0.0


class DemaOpenCloseHullStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dema_length: PositiveInt = 4
    hull_period: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.67
    max_hold_bars: PositiveInt = 42
    warmup_days: PositiveInt = 30


class DemaOpenCloseHullStanceFlip(Strategy):
    """DEMA(close) vs DEMA(open) flip with n=1 Hull diff filter on long entries.

    FMZ index 5251 (自适应移动均线交易策略Adaptive-Moving-Average-Trading-
    Strategy.md). ``longCond = ma_short > ma_long and n1 >= n2``;
    ``shortCond = ma_short < ma_long``. Source ``period: 4h`` →
    ``4-HOUR-LAST-EXTERNAL``. Pine ``request.security`` weekly remap omitted;
    DEMAs computed on the chart timeframe directly.
    Changelog 2026-08-20: logic review; n=1 Hull filter matches Pine ``n1>=n2``;
    weekly ``request.security`` remap intentionally omitted on 4h bars.
    """

    def __init__(self, config: DemaOpenCloseHullStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.dema_length)
        self._dema_close = _DoubleExponentialMovingAverage(length)
        self._dema_open = _DoubleExponentialMovingAverage(length)
        half = max(1, round(int(config.hull_period) / 2))
        root = max(1, round(int(config.hull_period) ** 0.5))
        self._hull_wma_half = _WmaTracker(half)
        self._hull_wma_full = _WmaTracker(int(config.hull_period))
        self._hull_smooth = _WmaTracker(root)
        self._prev_close: float | None = None
        self._prev_hull: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._holding_limit_reached():
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _hull_diff(self, close: float) -> float | None:
        self._hull_wma_half.update(close)
        self._hull_wma_full.update(close)
        if not (self._hull_wma_half.initialized and self._hull_wma_full.initialized):
            return None
        diff = 2.0 * self._hull_wma_half.value - self._hull_wma_full.value
        self._hull_smooth.update(diff)
        if not self._hull_smooth.initialized:
            return None
        return self._hull_smooth.value

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        self._dema_close.update_raw(close)
        self._dema_open.update_raw(open_price)
        long_sig = short_sig = False
        n1 = self._hull_diff(close)
        n2 = self._prev_hull
        if trade and self._dema_close.initialized and self._dema_open.initialized and n1 is not None:
            ma_short = self._dema_close.value
            ma_long = self._dema_open.value
            if n2 is not None:
                long_sig = ma_short > ma_long and n1 >= n2
            short_sig = ma_short < ma_long
        if n1 is not None:
            self._prev_hull = n1
        self._prev_close = close
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                strategy_slug="dema-open-close-hull-stance-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-open-close-hull-stance-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._dema_close.reset()
        self._dema_open.reset()
        self._hull_wma_half.reset()
        self._hull_wma_full.reset()
        self._hull_smooth.reset()
        self._prev_close = None
        self._prev_hull = None
