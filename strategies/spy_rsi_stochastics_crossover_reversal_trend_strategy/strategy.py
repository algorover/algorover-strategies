from __future__ import annotations

from collections import deque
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


class WilderAverage:
    """Track Pine Script's seeded running moving average."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineRsi:
    """Calculate RSI with the RMA recurrence used by Pine Script."""

    def __init__(self, length: int) -> None:
        self.previous_close: float | None = None
        self.average_gain = WilderAverage(length)
        self.average_loss = WilderAverage(length)

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        average_gain = self.average_gain.update(max(change, 0.0))
        average_loss = self.average_loss.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


@dataclass(frozen=True)
class RsiDecision:
    """Return entry and exit flags for one completed source bar."""

    enter_long: bool = False
    enter_short: bool = False
    exit_long: bool = False
    exit_short: bool = False
    fast_rsi: float | None = None


def evaluate_rsi_crossovers(
    *,
    previous_fast: float,
    previous_slow: float,
    previous_sma: float,
    fast: float,
    slow: float,
    sma: float,
    upper_threshold: float,
    lower_threshold: float,
    upper_deadzone: float,
    lower_deadzone: float,
) -> RsiDecision:
    """Translate Pine crossover, deadzone, and exit expressions exactly."""
    crossed_up = (
        previous_fast <= previous_slow
        and fast > slow
        and previous_fast <= previous_sma
        and fast > sma
    )
    crossed_down = (
        previous_fast >= previous_slow
        and fast < slow
        and previous_fast >= previous_sma
        and fast < sma
    )
    in_deadzone = lower_deadzone < fast < upper_deadzone
    enter_long = crossed_up and not in_deadzone
    enter_short = crossed_down and not in_deadzone
    return RsiDecision(
        enter_long=enter_long,
        enter_short=enter_short,
        exit_long=enter_short or fast > upper_threshold,
        exit_short=enter_long or fast < lower_threshold,
        fast_rsi=fast,
    )


class RsiSignalEngine:
    """Build both RSI series and the SMA of fast RSI from completed closes."""

    def __init__(
        self,
        *,
        slow_rsi_length: int,
        fast_rsi_length: int,
        rsi_sma_length: int,
        upper_threshold: float,
        lower_threshold: float,
        upper_deadzone: float,
        lower_deadzone: float,
    ) -> None:
        if lower_deadzone >= upper_deadzone:
            raise ValueError("lower_deadzone must be less than upper_deadzone")
        if lower_threshold >= upper_threshold:
            raise ValueError("lower_threshold must be less than upper_threshold")
        self.slow_rsi = PineRsi(slow_rsi_length)
        self.fast_rsi = PineRsi(fast_rsi_length)
        self.fast_values: deque[float] = deque(maxlen=rsi_sma_length)
        self.rsi_sma_length = rsi_sma_length
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.upper_deadzone = upper_deadzone
        self.lower_deadzone = lower_deadzone
        self.previous: tuple[float, float, float] | None = None

    def update(self, close: float) -> RsiDecision:
        slow = self.slow_rsi.update(close)
        fast = self.fast_rsi.update(close)
        if fast is not None:
            self.fast_values.append(fast)
        if slow is None or fast is None or len(self.fast_values) < self.rsi_sma_length:
            return RsiDecision(fast_rsi=fast)

        sma = sum(self.fast_values) / self.rsi_sma_length
        current = (fast, slow, sma)
        if self.previous is None:
            self.previous = current
            return RsiDecision(fast_rsi=fast)
        decision = evaluate_rsi_crossovers(
            previous_fast=self.previous[0],
            previous_slow=self.previous[1],
            previous_sma=self.previous[2],
            fast=fast,
            slow=slow,
            sma=sma,
            upper_threshold=self.upper_threshold,
            lower_threshold=self.lower_threshold,
            upper_deadzone=self.upper_deadzone,
            lower_deadzone=self.lower_deadzone,
        )
        self.previous = current
        return decision


STRATEGY_SLUG = "spy-rsi-stochastics-crossover-reversal-trend-strategy"


class SpyRsiStochasticsCrossoverReversalTrendStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """FMZ 442645 dual-RSI crossover strategy configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "2-HOUR-LAST-INTERNAL"
    slow_rsi_length: PositiveInt = 64
    fast_rsi_length: PositiveInt = 9
    rsi_sma_length: PositiveInt = 3
    upper_threshold: float = 83.0
    lower_threshold: float = 25.0
    upper_deadzone: float = 61.0
    lower_deadzone: float = 39.0
    max_entries: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.067


class SpyRsiStochasticsCrossoverReversalTrendStrategy(Strategy):
    """Trade FMZ 442645 from completed two-hour bars in both directions.

    Cross-event pyramid bounded by the source ``pyramiding = 3`` (``max_entries``): every
    entry and same-side add is one ``order_fraction`` leg sized by the shared managed
    capital-fraction decision with the Runtime snapshot (filled gross plus reserved
    opening orders), so ``order_fraction x max_entries`` must fit the exposure envelope.
    Reversals close reduce-only first and open the new side on a later bar only when flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar's high/low breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing, no entry)
    until flat with nothing pending; a net position without a strategy position record is
    closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed per-leg sizing replacing fixed
    ``order_quantity``, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SpyRsiStochasticsCrossoverReversalTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_entries > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.instrument: Instrument | None = None
        self.signal = self._new_signal()
        self.entry_count = 0
        self.pending_reversal: OrderSide | None = None
        self._exit_pending = False

    def _new_signal(self) -> RsiSignalEngine:
        return RsiSignalEngine(
            slow_rsi_length=self.config.slow_rsi_length,
            fast_rsi_length=self.config.fast_rsi_length,
            rsi_sma_length=self.config.rsi_sma_length,
            upper_threshold=self.config.upper_threshold,
            lower_threshold=self.config.lower_threshold,
            upper_deadzone=self.config.upper_deadzone,
            lower_deadzone=self.config.lower_deadzone,
        )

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
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        decision = self.signal.update(close)
        if not allow_orders:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not is_long and not is_short:
            self.entry_count = 0
            if self._has_pending_orders():
                return
            side = self.pending_reversal
            self.pending_reversal = None
            if side is not None:
                self._submit_entry(side, close)
            elif decision.enter_long:
                self._submit_entry(OrderSide.BUY, close)
            elif decision.enter_short:
                self._submit_entry(OrderSide.SELL, close)
            return

        if is_long and decision.exit_long:
            if decision.enter_short:
                self.pending_reversal = OrderSide.SELL
            self._close_position()
            return
        if is_short and decision.exit_short:
            if decision.enter_long:
                self.pending_reversal = OrderSide.BUY
            self._close_position()
            return

        same_side_signal = (
            is_long and decision.enter_long
        ) or (
            is_short and decision.enter_short
        )
        if same_side_signal and self.entry_count < self.config.max_entries:
            self._submit_entry(OrderSide.BUY if is_long else OrderSide.SELL, close)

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _close_position(self) -> None:
        if not self._has_pending_orders():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed-sized leg and enforce the source pyramiding ceiling."""
        if self._has_pending_orders() or self.entry_count >= self.config.max_entries:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self.entry_count += 1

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
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self.entry_count = 0
        self.pending_reversal = None
        self._exit_pending = False
