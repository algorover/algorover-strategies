from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _population_stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return sqrt(sum((v - mean) ** 2 for v in values) / len(values))


class BsVolBreakoutTrailConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    chart_timeframe_minutes: PositiveInt = 1440
    volatility_lookback: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 1.0
    trailing_stop_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 60


class BsVolBreakoutTrail(Strategy):
    """Black-Scholes-style log-volatility breakout with percent trail exit.

    FMZ index 3381 (Black-Scholes-Volatility-Breakout-Trading-Strategy-with-
    Dynamic-Trailing-Stop-Optimization.md). Executable Pine: annualized stdev of
    log returns sets ``expectedMove`` around ``close[1]``; long/short on threshold
    break; ``strategy.exit`` refreshes percent stop and ``trail_points`` from each
    bar's close. No MA filter. ``chart_timeframe_minutes=1440`` matches source
    ``period: 1d``. Differs from ``black_scholes_volatility_adjusted_breakout``
    (MA filter, expected-move trail). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-14: vol stdev now includes the current bar log return (Pine
    ``ta.stdev(logReturn, lookback)`` on the signal bar).
    """

    def __init__(self, config: BsVolBreakoutTrailConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.volatility_lookback) + 2)
        self._trail_high: float | None = None
        self._trail_low: float | None = None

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
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        side = self._signal(close)
        self._closes.append(close)
        if self._manage_exit(close, high, low):
            self._trail_high = None
            self._trail_low = None
            return
        if side is None or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if side == OrderSide.BUY:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
                self._trail_high = high
                self._trail_low = None
        elif side == OrderSide.SELL:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
                self._trail_low = low
                self._trail_high = None

    def _signal(self, close: float) -> OrderSide | None:
        lookback = int(self.config.volatility_lookback)
        if len(self._closes) < lookback:
            return None
        closes = list(self._closes)
        prev_close = closes[-1]
        window = (closes + [close])[-(lookback + 1) :]
        log_returns = [log(cur / prev) for prev, cur in zip(window, window[1:])]
        periods_per_year = (252 * 390) / int(self.config.chart_timeframe_minutes)
        volatility = _population_stdev(log_returns) * sqrt(periods_per_year)
        expected_move = prev_close * volatility * sqrt(1.0 / periods_per_year)
        upper = prev_close + expected_move
        lower = prev_close - expected_move
        if close > upper:
            return OrderSide.BUY
        if close < lower:
            return OrderSide.SELL
        return None

    def _manage_exit(self, close: float, high: float, low: float) -> bool:
        sl = float(self.config.stop_loss_pct) / 100.0
        trail = float(self.config.trailing_stop_pct) / 100.0
        if self.portfolio.is_net_long(self.config.instrument_id):
            fixed_stop = close * (1.0 - sl)
            self._trail_high = high if self._trail_high is None else max(self._trail_high, high)
            trail_stop = self._trail_high - close * trail
            stop = max(fixed_stop, trail_stop)
            if low <= stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        elif self.portfolio.is_net_short(self.config.instrument_id):
            fixed_stop = close * (1.0 + sl)
            self._trail_low = low if self._trail_low is None else min(self._trail_low, low)
            trail_stop = self._trail_low + close * trail
            stop = min(fixed_stop, trail_stop)
            if high >= stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bs-vol-breakout-trail",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bs-vol-breakout-trail",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._trail_high = None
        self._trail_low = None
