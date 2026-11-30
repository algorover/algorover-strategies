from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderAverage:
    """Calculate Pine-style RMA with an SMA seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineSupertrend:
    """Reproduce `ta.supertrend`, including Pine's direction sign convention."""

    def __init__(self, factor: float, atr_period: int) -> None:
        if factor <= 0:
            raise ValueError("Supertrend factor must be positive")
        self.factor = factor
        self.atr = WilderAverage(atr_period)
        self.previous_close: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.previous_direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        """Return 1 for downtrend, -1 for uptrend, or None during warm-up."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        atr = self.atr.update(true_range)
        if atr is None:
            self.previous_close = close
            return None

        midpoint = (high + low) / 2.0
        upper = midpoint + self.factor * atr
        lower = midpoint - self.factor * atr
        if self.previous_upper is not None and self.previous_lower is not None:
            if not (upper < self.previous_upper or self.previous_close > self.previous_upper):
                upper = self.previous_upper
            if not (lower > self.previous_lower or self.previous_close < self.previous_lower):
                lower = self.previous_lower

        if self.previous_direction is None:
            direction = 1
        elif self.previous_direction == 1:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1

        self.previous_close = close
        self.previous_upper = upper
        self.previous_lower = lower
        self.previous_direction = direction
        return direction


class PineMovingAverage:
    """Calculate a Pine-style EMA or SMA and return None until an SMA is ready."""

    def __init__(self, length: int, average_type: str) -> None:
        if length <= 0:
            raise ValueError("Moving-average length must be positive")
        if average_type not in {"EMA", "SMA"}:
            raise ValueError("Moving-average type must be EMA or SMA")
        self.length = length
        self.average_type = average_type
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None
        self.window: deque[float] = deque(maxlen=length)

    def update(self, source: float) -> float | None:
        if self.average_type == "EMA":
            self.value = source if self.value is None else self.alpha * source + (1.0 - self.alpha) * self.value
            return self.value
        self.window.append(source)
        if len(self.window) < self.length:
            return None
        return sum(self.window) / self.length


class PineMacd:
    """Calculate the source MACD histogram with independently selected MA types."""

    def __init__(
        self,
        fast_length: int,
        slow_length: int,
        signal_length: int,
        oscillator_ma_type: str,
        signal_ma_type: str,
    ) -> None:
        self.fast = PineMovingAverage(fast_length, oscillator_ma_type)
        self.slow = PineMovingAverage(slow_length, oscillator_ma_type)
        self.signal = PineMovingAverage(signal_length, signal_ma_type)

    def update(self, close: float) -> float | None:
        """Return the histogram value, or None while any selected SMA is warming."""
        fast = self.fast.update(close)
        slow = self.slow.update(close)
        if fast is None or slow is None:
            return None
        macd = fast - slow
        signal = self.signal.update(macd)
        return None if signal is None else macd - signal


def entry_signal(
    direction_1: int | None,
    direction_2: int | None,
    histogram: float | None,
    trade_direction: str,
) -> str | None:
    """Return LONG or SHORT only when both trends and MACD match the source."""
    if trade_direction not in {"long", "short", "both"}:
        raise ValueError("Trade direction must be long, short, or both")
    if direction_1 is None or direction_2 is None or histogram is None:
        return None
    if trade_direction in {"long", "both"} and direction_1 < 0 and direction_2 < 0 and histogram > 0:
        return "LONG"
    if trade_direction in {"short", "both"} and direction_1 > 0 and direction_2 > 0 and histogram < 0:
        return "SHORT"
    return None


def should_exit_long(direction_1: int | None, direction_2: int | None, histogram: float | None) -> bool:
    """Return whether the source closes a long position on this completed bar."""
    return histogram is not None and (direction_1 == 1 or direction_2 == 1 or histogram < 0)


def should_exit_short(direction_1: int | None, direction_2: int | None, histogram: float | None) -> bool:
    """Return whether the source closes a short position on this completed bar."""
    return histogram is not None and (direction_1 == -1 or direction_2 == -1 or histogram > 0)


STRATEGY_SLUG = "dual-supertrend-macd"


class DualSupertrendMacdStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 427910 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    trade_direction: str = "both"
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    oscillator_ma_type: str = "EMA"
    signal_ma_type: str = "EMA"
    supertrend_period_1: PositiveInt = 10
    supertrend_factor_1: PositiveFloat = 3.0
    supertrend_period_2: PositiveInt = 20
    supertrend_factor_2: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074


class DualSupertrendMacdStrategy(Strategy):
    """Dual-Supertrend and MACD strategy migrated from FMZ 427910.

    The source fixed 1-unit entry maps to ``order_fraction`` of initial_capital x
    leverage through the shared managed capital-fraction decision with the Runtime
    exposure snapshot. The source's doubled netting reversal order is replaced by a
    reduce-only close first and a new entry in ``on_position_closed`` only when flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry, then latches until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit, exit latch and reduce-only shutdown.
    """

    def __init__(self, config: DualSupertrendMacdStrategyConfig) -> None:
        super().__init__(config)
        if config.trade_direction not in {"long", "short", "both"}:
            raise ValueError("Trade direction must be long, short, or both")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrend_1 = PineSupertrend(config.supertrend_factor_1, config.supertrend_period_1)
        self.supertrend_2 = PineSupertrend(config.supertrend_factor_2, config.supertrend_period_2)
        self.macd = PineMacd(
            config.fast_length,
            config.slow_length,
            config.signal_length,
            config.oscillator_ma_type,
            config.signal_ma_type,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _update(self, bar: Bar) -> tuple[str | None, bool, bool]:
        """Advance indicators; return (entry signal, long exit, short exit)."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        direction_1 = self.supertrend_1.update(high, low, close)
        direction_2 = self.supertrend_2.update(high, low, close)
        histogram = self.macd.update(close)
        signal = entry_signal(direction_1, direction_2, histogram, self.config.trade_direction)
        return (
            signal,
            should_exit_long(direction_1, direction_2, histogram),
            should_exit_short(direction_1, direction_2, histogram),
        )

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signal, exit_long, exit_short = self._update(bar)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        close = bar.close.as_double()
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
        if self._has_pending():
            return
        if signal is not None:
            side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
            if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
                return
            if in_position:
                # Close the opposite side first; open only once actually flat.
                self._deferred_entry = (side, close)
                self.close_all_positions(instrument_id, reduce_only=True)
                return
            self._enter(side, close)
        elif is_long and exit_long:
            self.close_all_positions(instrument_id, reduce_only=True)
        elif is_short and exit_short:
            self.close_all_positions(instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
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
            # Net position without a strategy position record: exit rather than hold.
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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
