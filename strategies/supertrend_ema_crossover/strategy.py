from __future__ import annotations

from dataclasses import dataclass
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


STRATEGY_SLUG = "supertrend-ema-crossover"


@dataclass(frozen=True)
class SignalState:
    """Return structure for a completed indicator update."""

    ema: float | None
    supertrend_direction: int | None


class EmaState:
    """Calculate the source EMA using its first-close recursive seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self.value is None:
            self.value = close
            return self.value

        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * close + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class SupertrendState:
    """Calculate TradingView-style Supertrend direction from completed bars."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self._true_ranges: list[float] = []
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._upper_band: float | None = None
        self._lower_band: float | None = None
        self._supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        previous_close = self._previous_close
        if previous_close is None:
            true_range = high - low
        else:
            true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))

        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.atr_period:
                self._atr = sum(self._true_ranges) / self.atr_period
        else:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        if self._atr is None:
            self._previous_close = close
            return None

        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self.factor * self._atr
        basic_lower = midpoint - self.factor * self._atr
        previous_upper = self._upper_band
        previous_lower = self._lower_band
        previous_supertrend = self._supertrend

        if previous_upper is None or previous_lower is None or previous_close is None:
            upper_band = basic_upper
            lower_band = basic_lower
        else:
            upper_band = (
                basic_upper
                if basic_upper < previous_upper or previous_close > previous_upper
                else previous_upper
            )
            lower_band = (
                basic_lower
                if basic_lower > previous_lower or previous_close < previous_lower
                else previous_lower
            )

        if previous_supertrend is None or previous_upper is None:
            direction = 1
        elif previous_supertrend == previous_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self._upper_band = upper_band
        self._lower_band = lower_band
        self.direction = direction
        self._supertrend = lower_band if direction < 0 else upper_band
        self._previous_close = close
        return direction

    def reset(self) -> None:
        self._true_ranges.clear()
        self._atr = None
        self._previous_close = None
        self._upper_band = None
        self._lower_band = None
        self._supertrend = None
        self.direction = None


def crossover_signal(
    *,
    previous_close: float | None,
    previous_ema: float | None,
    close: float,
    ema: float | None,
    supertrend_direction: int | None,
) -> str | None:
    """Return the source entry direction for a completed bar crossover."""
    if previous_close is None or previous_ema is None or ema is None:
        return None
    if supertrend_direction is None:
        return None
    if previous_close <= previous_ema and close > ema and supertrend_direction > 0:
        return "LONG"
    if previous_close >= previous_ema and close < ema and supertrend_direction < 0:
        return "SHORT"
    return None


def protective_exit_hit(
    *,
    high: float,
    low: float,
    entry_reference: float,
    is_long: bool,
    target_fraction: float,
    stop_fraction: float,
) -> bool:
    """Return whether the completed bar touched the fixed source exit levels."""
    if entry_reference <= 0.0:
        return False
    if is_long:
        target = entry_reference * (1.0 + target_fraction)
        stop = entry_reference * (1.0 - stop_fraction)
        return high >= target or low <= stop
    target = entry_reference * (1.0 - target_fraction)
    stop = entry_reference * (1.0 + stop_fraction)
    return low <= target or high >= stop


class SupertrendEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the Supertrend and EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    factor: PositiveFloat = 3.0
    ema_period: PositiveInt = 44
    target_fraction: PositiveFloat = 0.01
    stop_fraction: PositiveFloat = 0.01
    warmup_days: PositiveInt = 44
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0007336


class SupertrendEmaCrossover(Strategy):
    """Trade literal source crossovers with fixed target and stop levels.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source one-unit
    ``max_position_size`` maps to ``order_fraction`` at the benchmark-window median
    close). The source doubled-size reversal order is replaced by a reduce-only close
    first; the new side opens only in ``on_position_closed`` once flat with no pending
    orders. The source fixed stop/target (``stop_fraction``/``target_fraction`` from the
    entry reference) is the loss exit; after a restart without local state the reference
    is rebuilt from the actual average entry, a position without a strategy position
    record is closed, and every protective exit latches reduce-only closes until flat
    with nothing pending.
    """

    def __init__(self, config: SupertrendEmaCrossoverConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.ema = EmaState(config.ema_period)
        self.supertrend = SupertrendState(config.atr_period, float(config.factor))
        self._previous_close: float | None = None
        self._previous_ema: float | None = None
        self._entry_reference = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        required_days = max(self.config.atr_period, self.config.ema_period)
        if self.config.bar_type.spec.timedelta * required_days > timedelta(
            days=self.config.warmup_days,
        ):
            raise ValueError("warmup_days does not cover the indicator warm-up")
        if self.config.target_fraction >= 1.0 or self.config.stop_fraction >= 1.0:
            raise ValueError("protective exit fractions must be less than 1")
        if self.config.stop_fraction < 0.0001:
            raise ValueError("stop_fraction must be at least 0.0001")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_close = self._previous_close
        previous_ema = self._previous_ema
        state = self._update_signal_state(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if in_position and self._entry_reference <= 0.0:
            # Restart without local state: rebuild the reference from the actual average entry.
            self._entry_reference = self._fill_price() or 0.0
        exit_hit = in_position and (
            self._entry_reference <= 0.0
            or protective_exit_hit(
                high=high,
                low=low,
                entry_reference=self._entry_reference,
                is_long=is_long,
                target_fraction=float(self.config.target_fraction),
                stop_fraction=float(self.config.stop_fraction),
            )
        )
        if self._exit_pending or exit_hit:
            self._entry_reference = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending_orders():
            return

        signal = crossover_signal(
            previous_close=previous_close,
            previous_ema=previous_ema,
            close=close,
            ema=state.ema,
            supertrend_direction=state.supertrend_direction,
        )
        side = None
        if signal == "LONG" and not is_long:
            side = OrderSide.BUY
        elif signal == "SHORT" and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _update_signal_state(self, bar: Bar) -> SignalState:
        close = bar.close.as_double()
        ema = self.ema.update(close)
        direction = self.supertrend.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._previous_close = close
        self._previous_ema = ema
        return SignalState(ema=ema, supertrend_direction=direction)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_reference = close
        self.submit_order(order)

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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self.ema.reset()
        self.supertrend.reset()
        self._previous_close = None
        self._previous_ema = None
        self._entry_reference = 0.0
        self._exit_pending = False
        self._deferred_entry = None
