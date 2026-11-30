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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ehlers-stochastic-cyber-cycle"

def _entry_signal(
    current: float | None,
    previous: float | None,
    older: float | None,
    opposite_trade: bool,
) -> int:
    """Return the Pine entry direction for a signal-versus-lagged-signal cross."""
    if current is None or previous is None or older is None:
        return 0
    crossed_up = current > previous and previous <= older
    crossed_down = current < previous and previous >= older
    if crossed_up:
        return -1 if opposite_trade else 1
    if crossed_down:
        return 1 if opposite_trade else -1
    return 0


def _should_close_losing_position(open_profit: float, bars_since_entry: int) -> bool:
    """Match the source exit after nine completed losing bars."""
    return open_profit < 0.0 and bars_since_entry > 8


class _CyberCycleState:
    """Calculate the Pine cyber-cycle signal with its original bootstrap rules."""

    def __init__(self, alpha: float, stochastic_length: int) -> None:
        self.alpha = alpha
        self.stochastic_length = stochastic_length
        self.sources: deque[float] = deque(maxlen=4)
        self.smooths: deque[float | None] = deque(maxlen=3)
        self.cycles: deque[float | None] = deque(maxlen=8)
        self.stochastic_values: deque[float] = deque(maxlen=stochastic_length)
        self.value1_values: deque[float | None] = deque(maxlen=4)
        self.signals: deque[float | None] = deque(maxlen=3)

    def update(self, source: float, opposite_trade: bool) -> int:
        self.sources.append(source)
        smooth = self._smooth()
        prior_seventh = self.cycles[-7] if len(self.cycles) >= 7 else None
        cycle = self._cycle(smooth, prior_seventh)
        self.smooths.append(smooth)
        self.cycles.append(cycle)

        value1 = self._stochastic(cycle)
        self.value1_values.append(value1)
        signal = self._weighted_signal()
        self.signals.append(signal)
        current, previous, older = self._last_three(self.signals)
        return _entry_signal(current, previous, older, opposite_trade)

    def _smooth(self) -> float | None:
        if len(self.sources) < 4:
            return None
        return (
            self.sources[-1]
            + 2.0 * self.sources[-2]
            + 2.0 * self.sources[-3]
            + self.sources[-4]
        ) / 6.0

    def _cycle(self, smooth: float | None, prior_seventh: float | None) -> float | None:
        if len(self.sources) < 3:
            return None
        if prior_seventh is None:
            return (self.sources[-1] - 2.0 * self.sources[-2] + self.sources[-3]) / 4.0
        if (
            smooth is None
            or len(self.smooths) < 2
            or self.smooths[-1] is None
            or self.smooths[-2] is None
            or len(self.cycles) < 2
            or self.cycles[-1] is None
            or self.cycles[-2] is None
        ):
            return None
        decay = 1.0 - self.alpha
        coefficient = (1.0 - 0.5 * self.alpha) ** 2
        smooth_difference = smooth - 2.0 * self.smooths[-1] + self.smooths[-2]
        return (
            coefficient * smooth_difference
            + 2.0 * decay * self.cycles[-1]
            - decay * decay * self.cycles[-2]
        )

    def _stochastic(self, cycle: float | None) -> float | None:
        if cycle is None:
            return None
        self.stochastic_values.append(cycle)
        if len(self.stochastic_values) < self.stochastic_length:
            return None
        lowest = min(self.stochastic_values)
        spread = max(self.stochastic_values) - lowest
        if spread == 0.0:
            return None
        return (cycle - lowest) / spread

    def _weighted_signal(self) -> float | None:
        if len(self.value1_values) < 4 or any(value is None for value in self.value1_values):
            return None
        current, previous, older, oldest = self.value1_values
        return 2.0 * ((4.0 * oldest + 3.0 * older + 2.0 * previous + current) / 10.0 - 0.5)

    @staticmethod
    def _last_three(values: deque[float | None]) -> tuple[float | None, float | None, float | None]:
        if len(values) < 3:
            return None, None, None
        return values[-1], values[-2], values[-3]

    def reset(self) -> None:
        self.sources.clear()
        self.smooths.clear()
        self.cycles.clear()
        self.stochastic_values.clear()
        self.value1_values.clear()
        self.signals.clear()


class EhlersStochasticCyberCycleConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    alpha: PositiveFloat = 0.07
    lag: PositiveInt = 9
    stochastic_length: PositiveInt = 8
    opposite_trade: bool = True
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EhlersStochasticCyberCycle(Strategy):
    """FMZ 439084 Ehlers stochastic cyber-cycle reversal strategy.

    The unused Pine lag input remains configurable for source compatibility.
    Entries reverse on signal turns by default. A losing position closes after
    nine bars (source rule).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A signal turn against the open position closes it
    reduce-only first and defers the new entry until on_position_closed proves the
    account flat with no pending orders. The added stop_loss_pct loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price. Stop and timed exits latch until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EhlersStochasticCyberCycleConfig) -> None:
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cycle = _CyberCycleState(
            alpha=float(config.alpha),
            stochastic_length=int(config.stochastic_length),
        )
        self._bars_since_entry = 0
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
            self._cycle.update(self._source(data), bool(self.config.opposite_trade))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        signal = self._cycle.update(self._source(bar), bool(self.config.opposite_trade))
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        has_position = is_long or is_short
        self._bars_since_entry = self._bars_since_entry + 1 if has_position else 0
        stop_hit = has_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._bars_since_entry = 0
            if self._latch_exit(has_position):
                return
            is_long = is_short = has_position = False

        if signal != 0 and not self._has_pending_orders():
            already_aligned = (signal == 1 and is_long) or (signal == -1 and is_short)
            if not already_aligned:
                side = OrderSide.BUY if signal == 1 else OrderSide.SELL
                self._bars_since_entry = 0
                if has_position:
                    # Reverse by closing first; open only once flat with nothing pending.
                    self._deferred_entry = (side, bar.close.as_double())
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    return
                self._enter(side, bar.close.as_double())

        if (
            has_position
            and not self._has_pending_orders()
            and _should_close_losing_position(self._open_profit(bar), self._bars_since_entry)
        ):
            self._latch_exit(True)
            self._bars_since_entry = 0

    @staticmethod
    def _source(bar: Bar) -> float:
        return (bar.high.as_double() + bar.low.as_double()) / 2.0

    def _open_profit(self, bar: Bar) -> float:
        return sum(
            position.unrealized_pnl(bar.close).as_double()
            for position in self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._cycle.reset()
        self._bars_since_entry = 0
        self._exit_pending = False
        self._deferred_entry = None
