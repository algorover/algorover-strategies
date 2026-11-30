from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mean-reversal-breakout-strategy"


class MeanReversalBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only Buy The Dip strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    dipness: PositiveFloat = 2.0
    smoothing_period: PositiveInt = 10
    exit_after_bars: PositiveInt = 20
    atr_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _PineDipSignal:
    """Reproduce Pine v3 ATR, SMA, and crossunder calculations bar by bar."""

    def __init__(self, atr_period: int, smoothing_period: int, dipness: float) -> None:
        self.atr_period = atr_period
        self.smoothing_period = smoothing_period
        self.dipness = dipness
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._seed_true_ranges: deque[float] = deque(maxlen=atr_period)
        self._dip_values: deque[float] = deque(maxlen=smoothing_period)
        self._previous_low: float | None = None
        self._previous_sma: float | None = None

    @property
    def initialized(self) -> bool:
        return self._previous_sma is not None

    def update(self, high: float, low: float, close: float) -> bool:
        """Update state and return whether low crossed under the dip SMA."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if self._atr is None:
            self._seed_true_ranges.append(true_range)
            if len(self._seed_true_ranges) == self.atr_period:
                self._atr = sum(self._seed_true_ranges) / self.atr_period
        else:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        current_sma: float | None = None
        if self._atr is not None:
            self._dip_values.append(low - self._atr * self.dipness)
            if len(self._dip_values) == self.smoothing_period:
                current_sma = sum(self._dip_values) / self.smoothing_period

        crossed = (
            current_sma is not None
            and self._previous_low is not None
            and self._previous_sma is not None
            and low < current_sma
            and self._previous_low >= self._previous_sma
        )
        self._previous_low = low
        self._previous_sma = current_sma
        return crossed

    def reset(self) -> None:
        self._previous_close = None
        self._atr = None
        self._seed_true_ranges.clear()
        self._dip_values.clear()
        self._previous_low = None
        self._previous_sma = None


class MeanReversalBreakout(Strategy):
    """Buy a downward low-price cross of an ATR-adjusted moving average.

    Every signal is retained for the timed exit condition. This matches
    ``buyCondition[exit_after_bars]`` even when a later entry signal occurs
    while the strategy already holds its single long position.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The source exits only on the
    delayed signal; a percent stop from the actual average entry is added
    (restart-safe: a long without a strategy position record is closed) and latches
    (cancel open orders, keep closing reduce-only) until actually flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, added average-entry
    percent stop and exit latch.
    """

    def __init__(self, config: MeanReversalBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal = _PineDipSignal(
            atr_period=config.atr_period,
            smoothing_period=config.smoothing_period,
            dipness=config.dipness,
        )
        self._signal_history: deque[bool] = deque(maxlen=config.exit_after_bars + 1)
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: object) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.signal.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        buy_signal = self.signal.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._signal_history.append(buy_signal)
        delayed_exit = (
            len(self._signal_history) > self.config.exit_after_bars
            and self._signal_history[0]
        )

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if self._has_pending():
            return

        if delayed_exit and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if buy_signal and not is_long:
            self._enter_long(bar.close.as_double())

    def _stop_hit(self, low: float) -> bool:
        """Percent stop from the actual average entry, checked on completed bars."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net long without a strategy position record: exit rather than hold unprotected.
            return True
        return low * 100.0 <= avg * (100.0 - float(self.config.stop_loss_pct))

    def _enter_long(self, price: float) -> None:
        """Submit one managed-size market buy."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._signal_history.clear()
        self._exit_pending = False
        self._deferred_entry = None
