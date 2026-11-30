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


STRATEGY_SLUG = "double-k-crossbow"


class _Sma:
    """Maintain a Pine-compatible simple moving average over valid values."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self.initialized = False

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = sum(self._values) / len(self._values)
        self.initialized = True
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = 0.0
        self.initialized = False


class _RocSma:
    """Calculate ``sma(roc(source, roc_period), sma_period)``."""

    def __init__(self, roc_period: int, sma_period: int, weight: int) -> None:
        self._sources: deque[float] = deque(maxlen=roc_period + 1)
        self._sma = _Sma(sma_period)
        self._weight = weight

    def update(self, source: float) -> float | None:
        self._sources.append(source)
        if len(self._sources) < self._sources.maxlen:
            return None
        previous = self._sources[0]
        if previous == 0.0:
            return None
        roc = 100.0 * (source - previous) / previous
        average = self._sma.update(roc)
        return None if average is None else average * self._weight

    def reset(self) -> None:
        self._sources.clear()
        self._sma.reset()


class _Reversal123:
    """Preserve the stateful 123 Reversal signal from the FMZ source."""

    def __init__(self, length: int, k_smoothing: int, d_length: int, level: float) -> None:
        self._closes: deque[float] = deque(maxlen=3)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._fast_sma = _Sma(k_smoothing)
        self._slow_sma = _Sma(d_length)
        self._level = level
        self.position = 0

    def update(self, high: float, low: float, close: float) -> int:
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return self.position
        highest = max(self._highs)
        lowest = min(self._lows)
        stochastic = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        fast = self._fast_sma.update(stochastic)
        if fast is None:
            return self.position
        slow = self._slow_sma.update(fast)
        if slow is None or len(self._closes) < 3:
            return self.position
        older, previous, current = self._closes
        if older < previous and current > previous and fast < slow and fast > self._level:
            self.position = 1
        elif older > previous and current < previous and fast > slow and fast < self._level:
            self.position = -1
        return self.position

    def reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._fast_sma.reset()
        self._slow_sma.reset()
        self.position = 0


class _SpecialK:
    """Calculate Martin Pring's weighted Special K and its persistent stance."""

    _COMPONENTS = (
        (10, 10, 1),
        (15, 10, 2),
        (20, 10, 3),
        (30, 15, 4),
        (40, 50, 1),
        (65, 65, 2),
        (75, 75, 3),
        (100, 100, 4),
        (195, 130, 1),
        (265, 130, 2),
        (390, 130, 3),
        (530, 195, 4),
    )

    def __init__(self, smooth: int) -> None:
        self._components = [_RocSma(*spec) for spec in self._COMPONENTS]
        self._oscillator_sma = _Sma(smooth)
        self.position = 0
        self.initialized = False

    def update(self, source: float) -> int:
        values = [component.update(source) for component in self._components]
        if any(value is None for value in values):
            return self.position
        oscillator = sum(value for value in values if value is not None)
        smoothed = self._oscillator_sma.update(oscillator)
        if smoothed is None:
            return self.position
        self.initialized = True
        if oscillator > smoothed:
            self.position = 1
        elif oscillator < smoothed:
            self.position = -1
        return self.position

    def reset(self) -> None:
        for component in self._components:
            component.reset()
        self._oscillator_sma.reset()
        self.position = 0
        self.initialized = False


class DoubleKCrossbowConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    reversal_level: PositiveFloat = 50.0
    special_k_smooth: PositiveInt = 10
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 31
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DoubleKCrossbow(Strategy):
    """Trade only when 123 Reversal and Special K have the same stance.

    FMZ strategy 429565 uses one-hour bars. A disagreement closes the current
    position, while an agreed opposite stance reverses it through market orders.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. An agreed opposite
    stance closes reduce-only first and opens the new side only from
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DoubleKCrossbowConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._reversal = _Reversal123(
            int(config.reversal_length),
            int(config.k_smoothing),
            int(config.d_length),
            float(config.reversal_level),
        )
        self._special_k = _SpecialK(int(config.special_k_smooth))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        target = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if target is None or self._has_pending():
            return
        if target == 0:
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if (target == 1 and is_long) or (target == -1 and is_short):
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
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

    def _advance_values(self, high: float, low: float, close: float) -> int | None:
        reversal = self._reversal.update(high, low, close)
        special_k = self._special_k.update(close)
        if not self._special_k.initialized:
            return None
        target = reversal if reversal == special_k else 0
        return -target if self.config.reverse else target

    def _advance(self, bar: Bar) -> int | None:
        return self._advance_values(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._reversal.reset()
        self._special_k.reset()
