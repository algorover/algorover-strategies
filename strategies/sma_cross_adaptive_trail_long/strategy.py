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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-adaptive-trail-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _population_stdev(values: deque[float]) -> float:
    data = list(values)
    if not data:
        return 0.0
    mean = sum(data) / len(data)
    return sqrt(sum((value - mean) ** 2 for value in data) / len(data))


class SmaCrossAdaptiveTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 50
    fancy_tests: bool = True
    trail_stop_pct: PositiveFloat = 2.0
    std_multiplier: PositiveFloat = 2.0
    stdev_length: PositiveInt = 20
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossAdaptiveTrailLong(Strategy):
    """Fast/slow SMA crossover long with adaptive trailing stop.

    FMZ index 5252 (自适应移动平均交叉追踪止损策略-Adaptive-Moving-Average-
    Crossover-with-Trailing-Stop-Loss-Strategy.md). Long on
    ``crossover(sma(5), sma(50))``; exit via ratcheting stop at
    ``max(close * (1 - percLoss), stop[1])`` where ``percLoss`` defaults to
    ``2 * stdev(ohlc4, 20) / close`` when ``fancy_tests`` is true. Long-only;
    short entry block is commented out in Pine. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-20: same-bar trailing stop check after entry matches Pine
    ``strategy.exit`` on the crossover bar.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The adaptive trailing stop is re-seeded from the current close after a restart and its
    distance is volatility-scaled without an upper bound, so the added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed daily low breaches
    the percentage below the actual average entry (``avg_px_open``), then latches (cancel
    orders, keep closing) until flat with nothing pending. A position without a strategy
    record, or an unexpected short, is closed through the same latch.
    """

    def __init__(self, config: SmaCrossAdaptiveTrailLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._ohlc4: deque[float] = deque(maxlen=int(config.stdev_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._trail_stop = 0.0
        self._exit_pending = False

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

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(bar.high.as_double(), low, is_long=is_long)
        long_sig = self._advance(bar, trade=True)
        perc_loss = self._loss_pct(bar)
        if self._exit_pending or risk_exit:
            self._trail_stop = 0.0
            if self._latch_exit(in_position):
                return
            is_long = False

        if is_long:
            stop_value = close * (1.0 - perc_loss)
            self._trail_stop = max(stop_value, self._trail_stop) if self._trail_stop > 0.0 else stop_value
            if self._trail_stop > 0.0 and low <= self._trail_stop:
                self.close_all_positions(trade_id, reduce_only=True)
                self._trail_stop = 0.0
                is_long = False

        if self._has_pending() or not long_sig or is_long:
            return
        if not self._enter(close):
            return
        self._trail_stop = close * (1.0 - perc_loss)
        if self._trail_stop > 0.0 and low <= self._trail_stop:
            self.close_all_positions(trade_id, reduce_only=True)
            self._trail_stop = 0.0

    def _loss_pct(self, bar: Bar) -> float:
        if not self.config.fancy_tests:
            return float(self.config.trail_stop_pct) * 0.01
        if len(self._ohlc4) < int(self.config.stdev_length):
            return float(self.config.trail_stop_pct) * 0.01
        close = bar.close.as_double()
        if close <= 0.0:
            return float(self.config.trail_stop_pct) * 0.01
        return float(self.config.std_multiplier) * _population_stdev(self._ohlc4) / close

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + close
        ) / 4.0
        self._ohlc4.append(ohlc4)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = False
        if self._fast.initialized and self._slow.initialized:
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            if trade and self._prev_fast is not None and self._prev_slow is not None:
                long_sig = _crossed_over(self._prev_fast, self._prev_slow, fast, slow)
            self._prev_fast = fast
            self._prev_slow = slow
        return long_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return low * 100.0 <= entry * (100.0 - pct)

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
        self._fast.reset()
        self._slow.reset()
        self._ohlc4.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._trail_stop = 0.0
        self._exit_pending = False
