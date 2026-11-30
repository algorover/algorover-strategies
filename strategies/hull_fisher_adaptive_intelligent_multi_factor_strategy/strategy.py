from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import log
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "hull-fisher-adaptive-intelligent-multi-factor-strategy"

PositionSide = Literal[-1, 0, 1]
PriceSource = Literal["open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"]


class RollingWma:
    """Calculate a full-window linearly weighted moving average."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self._values: deque[float] = deque(maxlen=length)
        self._weight_sum = length * (length + 1) / 2.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.length:
            return None
        return sum(weight * item for weight, item in enumerate(self._values, start=1)) / self._weight_sum

    def reset(self) -> None:
        self._values.clear()


class HullMovingAverage:
    """Calculate Pine v4 HMA from its three weighted moving averages."""

    def __init__(self, period: int) -> None:
        if period < 2:
            raise ValueError("period must be at least 2")
        self.period = period
        self._half = RollingWma(period // 2)
        self._full = RollingWma(period)
        self._smooth = RollingWma(max(1, int(round(sqrt(period)))))

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._smooth.update(2.0 * half - full)

    def reset(self) -> None:
        self._half.reset()
        self._full.reset()
        self._smooth.reset()


class CommodityChannelIndex:
    """Calculate CCI with the source's simple mean absolute deviation."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        mean = sum(self._values) / self.period
        deviation = sum(abs(item - mean) for item in self._values) / self.period
        if deviation == 0.0:
            return None
        return (value - mean) / (0.015 * deviation)

    def reset(self) -> None:
        self._values.clear()


class HullFisherTransform:
    """Calculate the recursive Fisher transform over recent HMA values."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.value: float | None = None
        self.previous_value: float | None = None
        self._normalized = 0.0
        self._values: deque[float] = deque(maxlen=length)

    def update(self, hma: float) -> float:
        self._values.append(hma)
        highest = max(self._values)
        lowest = min(self._values)
        raw = 0.66 * ((hma - lowest) / max(highest - lowest, 0.001) - 0.5) + 0.67 * self._normalized
        if raw > 0.99:
            bounded = 0.999
        elif raw < -0.99:
            bounded = -0.999
        else:
            bounded = raw
        previous = self.value if self.value is not None else 0.0
        self.previous_value = self.value
        self._normalized = bounded
        self.value = 0.5 * log((1.0 + bounded) / max(1.0 - bounded, 0.001)) + 0.5 * previous
        return self.value

    def reset(self) -> None:
        self.value = None
        self.previous_value = None
        self._normalized = 0.0
        self._values.clear()


@dataclass(frozen=True)
class SignalDecision:
    """Represent the source's entry target and independent exit conditions."""

    entry_side: PositionSide
    close_long: bool
    close_short: bool


def evaluate_signals(
    *,
    fisher: float,
    previous_fisher: float,
    hma: float,
    previous_hma: float,
    cci: float | None,
    previous_cci: float | None,
    upper_line: float,
    lower_line: float,
    entry_outside_lines: bool,
    entry_past_zero: bool,
    use_hma: bool,
    use_cci: bool,
    close_on_fisher: bool,
    close_on_hma: bool,
) -> SignalDecision:
    """Return the exact bar-close entry and exit conditions from the source."""
    fisher_rising = fisher > previous_fisher
    fisher_falling = fisher < previous_fisher
    hma_rising = hma > previous_hma
    hma_falling = hma < previous_hma
    cci_rising = cci is not None and previous_cci is not None and cci > previous_cci
    cci_falling = cci is not None and previous_cci is not None and cci < previous_cci

    long_filter = True
    short_filter = True
    if use_cci or use_hma:
        long_filter = cci_rising
        short_filter = cci_falling
    if use_hma:
        long_filter = long_filter and hma_rising
        short_filter = short_filter and hma_falling

    long_zone = (entry_outside_lines and fisher < lower_line) or (entry_past_zero and fisher > 0.0)
    short_zone = (entry_outside_lines and fisher > upper_line) or (entry_past_zero and fisher < 0.0)
    if fisher_rising and long_filter and long_zone:
        entry_side: PositionSide = 1
    elif fisher_falling and short_filter and short_zone:
        entry_side = -1
    else:
        entry_side = 0

    return SignalDecision(
        entry_side=entry_side,
        close_long=(close_on_fisher and fisher_falling) or (close_on_hma and hma_falling),
        close_short=(close_on_fisher and fisher_rising) or (close_on_hma and hma_rising),
    )


class HullFisherAdaptiveConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ 438940 defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 14
    signal_length: PositiveInt = 9
    upper_line: float = 5.0
    lower_line: float = -5.0
    price_source: PriceSource = "open"
    entry_outside_lines: bool = True
    entry_past_zero: bool = True
    use_hma: bool = True
    use_cci: bool = True
    close_on_fisher: bool = True
    close_on_hma: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767


class HullFisherAdaptiveStrategy(Strategy):
    """Trade Fisher direction with the source's optional HMA and CCI filters.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (managed ``order_fraction`` replaces the source's fixed
    ``quantity``). A reversal no longer submits one quantity-expanded netting order: the
    open side is closed reduce-only first and the new entry is deferred to
    ``on_position_closed``, which opens only when flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a signal bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. The current side is read from
    the actual net position, so a restart never trades against a stale internal side.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HullFisherAdaptiveConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.hma = HullMovingAverage(config.period)
        self.cci = CommodityChannelIndex(config.period)
        self.fisher = HullFisherTransform(config.signal_length)
        self._previous_hma: float | None = None
        self._previous_cci: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        decision = self._process_bar(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
        if decision is None or bar.ts_event < self.config.trade_start_ns:
            return
        side: PositionSide = 1 if is_long else (-1 if is_short else 0)
        self._apply_decision(decision, side, bar.close.as_double())

    def _source_price(self, bar: Bar) -> float:
        """Return the configured Pine source value for a confirmed bar."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = self.config.price_source
        if source == "open":
            return open_price
        if source == "high":
            return high
        if source == "low":
            return low
        if source == "close":
            return close
        if source == "hl2":
            return (high + low) / 2.0
        if source == "hlc3":
            return (high + low + close) / 3.0
        if source == "hlcc4":
            return (high + low + 2.0 * close) / 4.0
        return (open_price + high + low + close) / 4.0

    def _process_bar(self, bar: Bar) -> SignalDecision | None:
        """Update indicators and return the bar-close decision once it is defined."""
        source = self._source_price(bar)
        hma = self.hma.update(source)
        cci = self.cci.update(source)
        if hma is None:
            self._previous_cci = cci
            return None

        decision = None
        fisher = self.fisher.update(hma)
        previous_fisher = self.fisher.previous_value
        if previous_fisher is not None and self._previous_hma is not None:
            decision = evaluate_signals(
                fisher=fisher,
                previous_fisher=previous_fisher,
                hma=hma,
                previous_hma=self._previous_hma,
                cci=cci,
                previous_cci=self._previous_cci,
                upper_line=self.config.upper_line,
                lower_line=self.config.lower_line,
                entry_outside_lines=self.config.entry_outside_lines,
                entry_past_zero=self.config.entry_past_zero,
                use_hma=self.config.use_hma,
                use_cci=self.config.use_cci,
                close_on_fisher=self.config.close_on_fisher,
                close_on_hma=self.config.close_on_hma,
            )
        self._previous_hma = hma
        self._previous_cci = cci
        return decision

    def _apply_decision(self, decision: SignalDecision, side: PositionSide, price: float) -> None:
        """Apply exits before entries; a reversal closes first and opens once flat."""
        target = side
        if (target == 1 and decision.close_long) or (target == -1 and decision.close_short):
            target = 0
        if decision.entry_side != 0:
            target = decision.entry_side
        if target == side or self._has_pending():
            return
        order_side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if target != 0:
                self._deferred_entry = (order_side, price)
            return
        self._enter(order_side, price)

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
        """Stop is rebuilt from the cached average entry each bar, so it survives restarts."""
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
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.hma.reset()
        self.cci.reset()
        self.fisher.reset()
        self._previous_hma = None
        self._previous_cci = None
        self._exit_pending = False
        self._deferred_entry = None
