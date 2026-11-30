from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover_signals(
    previous_conversion: float,
    previous_base: float,
    conversion: float,
    base: float,
) -> tuple[bool, bool]:
    """Return the source-compatible long and short crossover flags."""
    long_signal = conversion > base and previous_conversion <= previous_base
    short_signal = conversion < base and previous_conversion >= previous_base
    return long_signal, short_signal


class _HighestLowestSumSma:
    """Replicate sma(highest(high, n) + lowest(low, n), 2)."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._range_sums: deque[float] = deque(maxlen=2)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return
        self._range_sums.append(max(self._highs) + min(self._lows))
        if len(self._range_sums) == self._range_sums.maxlen:
            self.value = sum(self._range_sums) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._range_sums.clear()
        self.value = None


STRATEGY_SLUG = "dynamic-ichimoku-crossover"


def _stop_hit(side: int, avg_entry_price: float | None, high: float, low: float,
              stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed."""
    if side == 0:
        return False
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicIchimokuCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DynamicIchimokuCrossover(Strategy):
    """Flip between long and short on the FMZ Ichimoku line crossovers.

    FMZ strategy 482445 calculates each line as the two-sample SMA of
    ``highest(high, period) + lowest(low, period)`` on four-hour bars.

    Managed runtime: one position sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot. Reversals close reduce-only first
    and open the new side only once flat with no pending orders. A
    ``stop_loss_pct`` stop from the actual average fill latches a reduce-only
    exit until flat with no orders.
    """

    def __init__(self, config: DynamicIchimokuCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._conversion = _HighestLowestSumSma(int(config.conversion_period))
        self._base = _HighestLowestSumSma(int(config.base_period))
        self._previous_conversion: float | None = None
        self._previous_base: float | None = None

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
        long_signal, short_signal = self._advance(bar, trade=True)
        close = bar.close.as_double()
        self._last_close = close
        current_side = self._current_side()
        if self._exit_pending or self._stop_required(bar, current_side):
            self._latch_risk_exit(current_side)
            return
        if self._has_pending():
            return
        if current_side == 0 and self._pending_reversal != 0 and not long_signal and not short_signal:
            # The reversal close filled while another order was still pending.
            target = self._pending_reversal
            self._pending_reversal = 0
            self._open(target, close)
            return
        if long_signal:
            self._reverse_or_enter(1, current_side, close)
        elif short_signal:
            self._reverse_or_enter(-1, current_side, close)

    def _open(self, target: int, price: float) -> None:
        self._enter(OrderSide.BUY if target > 0 else OrderSide.SELL, price)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _latch_risk_exit(self, current_side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if current_side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_required(self, bar: Bar, current_side: int) -> bool:
        if current_side == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(current_side, avg, bar.high.as_double(), bar.low.as_double(),
                         float(self.config.stop_loss_pct))

    def _reverse_or_enter(self, target: int, current_side: int, price: float) -> None:
        """Close the opposite side reduce-only first; open only once actually flat."""
        if current_side == target:
            return
        if current_side != 0:
            self.cancel_all_orders(self.config.instrument_id)
            self._pending_reversal = target
            self._last_close = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._open(target, self._last_close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        previous_conversion = self._previous_conversion
        previous_base = self._previous_base
        self._conversion.update(bar.high.as_double(), bar.low.as_double())
        self._base.update(bar.high.as_double(), bar.low.as_double())

        long_signal = short_signal = False
        if (
            trade
            and previous_conversion is not None
            and previous_base is not None
            and self._conversion.value is not None
            and self._base.value is not None
        ):
            long_signal, short_signal = crossover_signals(
                previous_conversion,
                previous_base,
                self._conversion.value,
                self._base.value,
            )

        if self._conversion.initialized and self._base.initialized:
            self._previous_conversion = self._conversion.value
            self._previous_base = self._base.value
        return long_signal, short_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
        self._conversion.reset()
        self._base.reset()
        self._previous_conversion = None
        self._previous_base = None
