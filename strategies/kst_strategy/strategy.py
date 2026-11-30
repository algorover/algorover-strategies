from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _RollingSma:
    """Maintain a fixed-size simple moving average in constant time."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque()
        self._total = 0.0

    def update(self, value: float) -> float | None:
        if len(self._values) == self._period:
            self._total -= self._values.popleft()
        self._values.append(value)
        self._total += value
        if len(self._values) < self._period:
            return None
        return self._total / self._period

    def reset(self) -> None:
        self._values.clear()
        self._total = 0.0


class _KstCalculator:
    """Calculate the four smoothed ROC components and KST signal line."""

    def __init__(
        self,
        roc_periods: tuple[int, int, int, int],
        roc_sma_periods: tuple[int, int, int, int],
        signal_period: int,
    ) -> None:
        self._roc_periods = roc_periods
        self._closes: deque[float] = deque(maxlen=max(roc_periods) + 1)
        self._roc_smas = tuple(_RollingSma(period) for period in roc_sma_periods)
        self._signal_sma = _RollingSma(signal_period)
        self._previous_kst: float | None = None
        self._previous_signal: float | None = None

    def update(self, close: float) -> tuple[bool, bool]:
        """Return a `(long_cross, short_cross)` pair for the new close."""
        self._closes.append(close)
        components: list[float | None] = []
        for roc_period, roc_sma in zip(self._roc_periods, self._roc_smas):
            if len(self._closes) <= roc_period:
                components.append(None)
                continue
            old_close = self._closes[-roc_period - 1]
            roc = 0.0 if old_close == 0.0 else 100.0 * (close - old_close) / old_close
            components.append(roc_sma.update(roc))

        if any(value is None for value in components):
            return False, False

        kst = sum(
            weight * value
            for weight, value in enumerate(components, start=1)
            if value is not None
        )
        signal = self._signal_sma.update(kst)
        if signal is None:
            return False, False

        long_cross = (
            self._previous_kst is not None
            and self._previous_signal is not None
            and kst > signal
            and self._previous_kst <= self._previous_signal
        )
        short_cross = (
            self._previous_kst is not None
            and self._previous_signal is not None
            and kst < signal
            and self._previous_kst >= self._previous_signal
        )
        self._previous_kst = kst
        self._previous_signal = signal
        return long_cross, short_cross

    def reset(self) -> None:
        self._closes.clear()
        for roc_sma in self._roc_smas:
            roc_sma.reset()
        self._signal_sma.reset()
        self._previous_kst = None
        self._previous_signal = None


STRATEGY_SLUG = "kst-strategy"


class KstStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the hourly FMZ KST crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    roc1_period: PositiveInt = 10
    roc2_period: PositiveInt = 15
    roc3_period: PositiveInt = 20
    roc4_period: PositiveInt = 30
    roc1_sma_period: PositiveInt = 10
    roc2_sma_period: PositiveInt = 10
    roc3_sma_period: PositiveInt = 10
    roc4_sma_period: PositiveInt = 15
    signal_period: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class KstStrategy(Strategy):
    """Trade FMZ KST and signal-line crosses with one net position.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` 1.0 maps to ``order_fraction``
    1.0 at venue leverage 1 with envelope 1.0, so new entries are rejected while current
    equity is below initial capital). An opposite cross closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until flat
    with nothing pending. A position without a strategy position record (for example
    after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KstStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._calculator = _KstCalculator(
            roc_periods=(
                config.roc1_period,
                config.roc2_period,
                config.roc3_period,
                config.roc4_period,
            ),
            roc_sma_periods=(
                config.roc1_sma_period,
                config.roc2_sma_period,
                config.roc3_sma_period,
                config.roc4_sma_period,
            ),
            signal_period=config.signal_period,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._calculator.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_cross, short_cross = self._calculator.update(bar.close.as_double())
        self._trade(bar, long_cross, short_cross)

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
            )
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._calculator.reset()
