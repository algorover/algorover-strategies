from __future__ import annotations

from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-moving-average-crossover-trading-strategy"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99

SignalAction = Literal["enter_long", "enter_short", "close_long", "close_short"]


def signal_action(
    *,
    close: float,
    ema: float,
    histogram: float,
    signal: float,
    is_long: bool,
    is_short: bool,
) -> SignalAction | None:
    """Return the first effective action in the source statement order."""
    # The source's first long branch is a subset of its second OR branch.
    if histogram > 0.0 and signal > 0.0:
        return None if is_long else "enter_long"
    # The source's first short branch is a subset of its second OR branch.
    if close < ema and histogram < 0.0 and signal < 0.0:
        return None if is_short else "enter_short"
    if histogram < 0.0 and is_long:
        return "close_long"
    if histogram > 0.0 and is_short:
        return "close_short"
    return None


class _MacdValues:
    """Calculate MACD line, signal line, and histogram from close prices."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal_average = ExponentialMovingAverage(signal_period)
        self.signal = 0.0
        self.histogram = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal_average.initialized

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        line = self.fast.value - self.slow.value
        self.signal_average.update_raw(line)
        if self.signal_average.initialized:
            self.signal = self.signal_average.value
            self.histogram = line - self.signal


class MomentumMovingAverageCrossoverTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based momentum and EMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 9
    ema_period: PositiveInt = 5
    tendies: bool = True
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00733596


class MomentumMovingAverageCrossoverTradingStrategy(Strategy):
    """Bar-based migration of FMZ strategy 442118.

    Strategy Refactor V3: the legacy fixed ``trade_size`` (1 HYPE) target-position
    orders are replaced by the shared capital-fraction decision with the Runtime
    exposure snapshot. A reversal no longer submits one netting order: it closes
    reduce-only first and opens the new side only once ``on_position_closed`` proves
    the account flat with nothing pending (same bar only). Histogram exits and the
    added ``stop_loss_pct`` loss exit from the actual average fill cancel open orders
    and latch reduce-only closes until actually flat. ``tendies`` is kept for source
    compatibility and has no effect, as before.
    """

    def __init__(self, config: MomentumMovingAverageCrossoverTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("MACD fast period must be less than slow period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not STOP_LOSS_PCT_MIN <= float(config.stop_loss_pct) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_pct must be within [0.1, 99.99]")

        self.instrument: Instrument | None = None
        self.macd = _MacdValues(config.fast_period, config.slow_period, config.signal_period)
        self.ema = ExponentialMovingAverage(config.ema_period)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _advance(self, close: float) -> bool:
        self.ema.update_raw(close)
        self.macd.update_raw(close)
        return self.ema.initialized and self.macd.initialized

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        ready = self._advance(close)
        if not trade:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit()
            return
        if not ready:
            return
        action = signal_action(
            close=close,
            ema=self.ema.value,
            histogram=self.macd.histogram,
            signal=self.macd.signal,
            is_long=is_long,
            is_short=is_short,
        )
        if action == "enter_long":
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif action == "enter_short":
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
        elif action in ("close_long", "close_short"):
            self._latch_exit()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, checked on completed bars.

        A net position without a strategy position record (e.g. after a restart) has no
        recoverable entry, so it is treated as hit and closed rather than left unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.macd = _MacdValues(self.config.fast_period, self.config.slow_period, self.config.signal_period)
        self.ema.reset()
        self._exit_pending = False
        self._deferred_entry = None
