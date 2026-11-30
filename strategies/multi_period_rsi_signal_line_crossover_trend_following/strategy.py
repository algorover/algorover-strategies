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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "multi-period-rsi-signal-line-crossover-trend-following"
MIN_STOP_LOSS_PCT = 0.1


class _MovingAverage:
    """Calculate the four moving-average variants offered by the source."""

    def __init__(self, period: int, method: str) -> None:
        self._period = period
        self._method = method
        self._values: deque[float] = deque(maxlen=period)
        self._first_sma: deque[float] = deque(maxlen=period)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self._method == "SMA":
            self._values.append(value)
            if len(self._values) == self._period:
                self.value = sum(self._values) / self._period
            return self.value
        if self._method == "TMA":
            self._values.append(value)
            if len(self._values) < self._period:
                return None
            self._first_sma.append(sum(self._values) / self._period)
            if len(self._first_sma) == self._period:
                self.value = sum(self._first_sma) / self._period
            return self.value
        if self._method == "EMA":
            alpha = 2.0 / (self._period + 1.0)
            self.value = value if self.value is None else alpha * value + (1.0 - alpha) * self.value
            return self.value
        self._seed.append(value) if self.value is None else None
        if self.value is None:
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
        else:
            self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value


class _UltimateRsi:
    """Produce Pine-compatible augmented RSI and signal-line values."""

    def __init__(self, length: int, method: str, smooth: int, signal_method: str) -> None:
        self._length = length
        self._closes: deque[float] = deque(maxlen=length)
        self._numerator = _MovingAverage(length, method)
        self._denominator = _MovingAverage(length, method)
        self._signal = _MovingAverage(smooth, signal_method)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None

    def update(self, close: float) -> tuple[float, float] | None:
        previous_close = self._previous_close
        self._previous_close = close
        self._closes.append(close)
        if len(self._closes) < self._length or previous_close is None:
            return None
        upper = max(self._closes)
        lower = min(self._closes)
        price_range = upper - lower
        if self._previous_upper is not None and upper > self._previous_upper:
            difference = price_range
        elif self._previous_lower is not None and lower < self._previous_lower:
            difference = -price_range
        else:
            difference = close - previous_close
        self._previous_upper = upper
        self._previous_lower = lower
        numerator = self._numerator.update(difference)
        denominator = self._denominator.update(abs(difference))
        if numerator is None or denominator is None:
            return None
        arsi = numerator / denominator * 50.0 + 50.0 if denominator != 0.0 else 50.0
        signal = self._signal.update(arsi)
        return None if signal is None else (arsi, signal)


def crossover(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""

    return previous_fast <= previous_slow and fast > slow


def crossunder(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""

    return previous_fast >= previous_slow and fast < slow


def signal_from_values(
    previous_arsi: float,
    previous_signal: float,
    arsi: float,
    signal: float,
) -> OrderSide | None:
    """Apply the source crossover direction and midpoint filters."""

    if crossover(previous_arsi, previous_signal, arsi, signal) and arsi < 50.0:
        return OrderSide.BUY
    if crossunder(previous_arsi, previous_signal, arsi, signal) and arsi > 50.0:
        return OrderSide.SELL
    return None


class MultiPeriodRsiSignalLineCrossoverTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    method: str = "RMA"
    smooth: PositiveInt = 14
    signal_method: str = "EMA"
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MultiPeriodRsiSignalLineCrossoverTrendFollowing(Strategy):
    """Reverse between long and short on filtered augmented-RSI crossovers.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (the legacy full-balance
    ``notional_fraction`` 1.0 maps to ``order_fraction`` 1.0 at leverage 1, so new
    entries are rejected while current equity is below initial capital). A reversal
    closes the open position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders, instead
    of one order sized for both legs. The source defines no loss exit; a percent
    stop from the actual average entry (``stop_loss_pct``) is checked on completed
    bars and latches: cancel open orders and keep closing reduce-only until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(
        self,
        config: MultiPeriodRsiSignalLineCrossoverTrendFollowingConfig,
    ) -> None:
        super().__init__(config)
        allowed_methods = {"EMA", "SMA", "RMA", "TMA"}
        if config.method not in allowed_methods or config.signal_method not in allowed_methods:
            raise ValueError("Moving-average method must be EMA, SMA, RMA, or TMA")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._indicator = _UltimateRsi(
            int(config.length),
            config.method,
            int(config.smooth),
            config.signal_method,
        )
        self._previous_arsi: float | None = None
        self._previous_signal: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        side = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None or self._has_pending():
            return
        close = bar.close.as_double()
        # Reversal closes reduce-only first; the new side opens only when flat.
        if side == OrderSide.BUY and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif side == OrderSide.SELL and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar) -> OrderSide | None:
        values = self._indicator.update(bar.close.as_double())
        if values is None:
            return None
        arsi, signal = values
        previous_arsi = self._previous_arsi
        previous_signal = self._previous_signal
        self._previous_arsi = arsi
        self._previous_signal = signal
        if previous_arsi is None or previous_signal is None:
            return None
        return signal_from_values(previous_arsi, previous_signal, arsi, signal)

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self._deferred_entry = None
