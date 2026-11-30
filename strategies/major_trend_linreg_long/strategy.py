from __future__ import annotations

from collections import deque
from datetime import timedelta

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


def _linreg(values: deque[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    n = len(window)
    xs = list(range(n))
    x_mean = sum(xs) / n
    y_mean = sum(window) / n
    num = sum((xs[i] - x_mean) * (window[i] - y_mean) for i in range(n))
    den = sum((xs[i] - x_mean) ** 2 for i in range(n))
    if den == 0.0:
        return None
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


STRATEGY_SLUG = "major-trend-linreg-long"


class MajorTrendLinregLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length_high: PositiveInt = 5
    length_low: PositiveInt = 5
    linreg_st: PositiveInt = 3
    linreg_st1: PositiveInt = 23
    linreg_lt: PositiveInt = 75
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MajorTrendLinregLong(Strategy):
    """Nested linear-regression major-trend long with signal close.

    FMZ index 4350 (大趋势指标多头策略Major-Trend-Indicator-Long.md).
    Pine MTIL: smoothed highest/lowest linreg bands with nested upper/lower
    bounds; long when ``x_y > upper`` and ``y_x > lower`` and short-term close
    linreg exceeds long-term; ``strategy.close`` when ``bull`` is false. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a signal bar breaches the percentage below the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending. A long without a strategy position record (e.g. after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    Changelog 2026-08-19: initial port.
    """

    def __init__(self, config: MajorTrendLinregLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length_high = int(config.length_high)
        length_low = int(config.length_low)
        st1 = int(config.linreg_st1)
        lt = int(config.linreg_lt)
        st = int(config.linreg_st)
        self._highs: deque[float] = deque(maxlen=length_high + 2)
        self._lows: deque[float] = deque(maxlen=length_low + 2)
        self._closes: deque[float] = deque(maxlen=lt + st + 5)
        self._x_y_inputs: deque[float] = deque(maxlen=st1 + 2)
        self._y_x_inputs: deque[float] = deque(maxlen=lt + 2)
        self._x_y_series: deque[float] = deque(maxlen=st1 + 10)
        self._y_x_series: deque[float] = deque(maxlen=st1 + 10)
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        exiting = self._exit_pending or stop_hit
        if not exiting and self._has_pending():
            return

        bull = self._advance(bar, trade=True)
        if exiting:
            if self._latch_exit(is_long):
                return
            is_long = False
        if bull is None or self._has_pending():
            return

        close = bar.close.as_double()
        if bull and not is_long:
            self._enter(OrderSide.BUY, close)
        elif not bull and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net long without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        length_high = int(self.config.length_high)
        length_low = int(self.config.length_low)
        st1 = int(self.config.linreg_st1)
        lt = int(self.config.linreg_lt)
        st = int(self.config.linreg_st)

        if len(self._highs) < length_high or len(self._lows) < length_low:
            return None

        x_i = max(list(self._highs)[-length_high:])
        y_i = min(list(self._lows)[-length_low:])
        self._x_y_inputs.append(x_i + high)
        self._y_x_inputs.append(y_i + low)

        x_y = _linreg(self._x_y_inputs, st1, 1)
        y_x = _linreg(self._y_x_inputs, lt, 1)
        if x_y is None or y_x is None:
            return None

        self._x_y_series.append(x_y)
        self._y_x_series.append(y_x)
        upper = _linreg(self._x_y_series, st1, 6)
        lower = _linreg(self._y_x_series, st1, 6)
        close_st = _linreg(self._closes, st, 1)
        close_lt = _linreg(self._closes, lt, 5)
        if upper is None or lower is None or close_st is None or close_lt is None:
            return None

        bull = x_y > upper and y_x > lower and close_st > close_lt
        if not trade:
            return bull
        return bull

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._x_y_inputs.clear()
        self._y_x_inputs.clear()
        self._x_y_series.clear()
        self._y_x_series.clear()
