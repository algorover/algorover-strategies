from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class DevickMaDiffCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 21
    close_hour: int = 17
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.66
    warmup_days: PositiveInt = 30


class DevickMaDiffCrossFlip(Strategy):
    """Devick double-EMA difference line crossover flip.

    FMZ index 3232 (Trend-Following-Strategy-Based-on-Moving-Average-Difference.md).
    ``n1 = ema(2*ema(close,p/2)-ema(close,p), sqrt(p))`` crosses lagged ``n2`` built
    from ``close[1]``. Optional ``strategy.close_all`` at ``close_hour`` UTC hour
    open (minute 0). Source ``period: 1h``.
    """

    def __init__(self, config: DevickMaDiffCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0 <= config.close_hour <= 23:
            raise ValueError("close_hour must be between 0 and 23")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        half = max(1, round(int(config.period) / 2))
        sqn = max(1, round(sqrt(int(config.period))))
        self._half_period = half
        self._full_period = int(config.period)
        self._sqn_period = sqn
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._ema_n1: float | None = None
        self._ema_fast_lag: float | None = None
        self._ema_slow_lag: float | None = None
        self._ema_n2: float | None = None
        self._prev_n1: float | None = None
        self._prev_n2: float | None = None
        self._prev_close: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if self._exit_pending or (ts.hour == self.config.close_hour and ts.minute == 0):
            self._exit_pending = True
            self.cancel_all_orders(iid)
            if is_long or is_short:
                self.close_all_positions(iid, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if state is None or self._has_pending():
            return
        buy = crossed_over(state["prev_n1"], state["prev_n2"], state["n1"], state["n2"])
        sell = crossed_under(state["prev_n1"], state["prev_n2"], state["n1"], state["n2"])
        close = bar.close.as_double()

        if buy:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif sell:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> dict[str, float] | None:
        close = bar.close.as_double()
        self._ema_fast = ema_next(self._ema_fast, close, self._half_period)
        self._ema_slow = ema_next(self._ema_slow, close, self._full_period)
        diff = 2.0 * self._ema_fast - self._ema_slow
        self._ema_n1 = ema_next(self._ema_n1, diff, self._sqn_period)

        if self._prev_close is not None:
            self._ema_fast_lag = ema_next(self._ema_fast_lag, self._prev_close, self._half_period)
            self._ema_slow_lag = ema_next(self._ema_slow_lag, self._prev_close, self._full_period)
            diff_lag = 2.0 * self._ema_fast_lag - self._ema_slow_lag
            self._ema_n2 = ema_next(self._ema_n2, diff_lag, self._sqn_period)

        self._prev_close = close
        if self._ema_n1 is None or self._ema_n2 is None:
            return None
        if self._prev_n1 is None or self._prev_n2 is None:
            self._prev_n1 = self._ema_n1
            self._prev_n2 = self._ema_n2
            return None

        state = {
            "n1": self._ema_n1,
            "n2": self._ema_n2,
            "prev_n1": self._prev_n1,
            "prev_n2": self._prev_n2,
        }
        self._prev_n1 = self._ema_n1
        self._prev_n2 = self._ema_n2
        return state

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
                strategy_slug="devick-ma-diff-cross-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="devick-ma-diff-cross-flip", instrument_id=str(self.config.instrument_id),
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
        self._exit_pending = False
        self._ema_fast = None
        self._ema_slow = None
        self._ema_n1 = None
        self._ema_fast_lag = None
        self._ema_slow_lag = None
        self._ema_n2 = None
        self._prev_n1 = None
        self._prev_n2 = None
        self._prev_close = None
