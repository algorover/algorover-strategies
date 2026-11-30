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


STRATEGY_SLUG = "quad-ma-trend-scalper"


class _MovingAverage:
    """Calculate a Pine-compatible SMA or SMA-seeded EMA."""

    def __init__(self, length: int, exponential: bool) -> None:
        self.length = length
        self.exponential = exponential
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, source: float) -> float | None:
        if not self.exponential:
            self._values.append(source)
            if len(self._values) == self.length:
                self.value = sum(self._values) / self.length
            return self.value

        if self.value is None:
            self._values.append(source)
            if len(self._values) == self.length:
                self.value = sum(self._values) / self.length
            return self.value

        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * source + (1.0 - alpha) * self.value
        return self.value


def _crossed_above(previous_left: float | None, previous_right: float | None, left: float, right: float) -> bool:
    """Return Pine crossover semantics for two current numeric values."""
    return previous_left is not None and previous_right is not None and previous_left <= previous_right and left > right


def _crossed_below(previous_left: float | None, previous_right: float | None, left: float, right: float) -> bool:
    """Return Pine crossunder semantics for two current numeric values."""
    return previous_left is not None and previous_right is not None and previous_left >= previous_right and left < right


def _signal_flags(
    previous: tuple[float | None, float | None, float | None],
    current: tuple[float, float, float, float],
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, long exit, short entry, and short exit flags."""
    previous_ma1, previous_ma2, previous_ma3 = previous
    ma1, ma2, ma3, ma4 = current
    fast_cross_up = _crossed_above(previous_ma1, previous_ma2, ma1, ma2)
    fast_cross_down = _crossed_below(previous_ma1, previous_ma2, ma1, ma2)
    return (
        fast_cross_up and ma1 > ma4,
        _crossed_below(previous_ma1, previous_ma3, ma1, ma3),
        fast_cross_down and ma1 < ma4,
        _crossed_above(previous_ma1, previous_ma3, ma1, ma3),
    )


class QuadMaTrendScalperConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    exponential: bool = False
    long_exponential: bool = True
    source: str = "close"
    fast_length: PositiveInt = 13
    slow_length: PositiveInt = 21
    long_length1: PositiveInt = 54
    long_length2: PositiveInt = 84
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class QuadMaTrendScalper(Strategy):
    """Trade the FMZ four-moving-average trend and exit crossovers.

    Fast MA crossovers enter in the direction allowed by the fourth MA.
    A cross between the fast MA and the first long MA closes the matching side.
    The original Pine SMA branch computes MA4 with long_length1; this behavior
    is intentionally retained even though long_length2 remains configurable for
    the default exponential branch.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy fixed 1 ETH
    order maps to ``order_fraction`` of ``initial_capital x leverage``. One position
    per side (Pine ``strategy.entry`` without pyramiding): a same-side entry signal
    does not add. A reversal closes the open position reduce-only first and opens
    only in ``on_position_closed`` once flat with no pending orders. The source has no
    loss exit, so ``stop_loss_pct`` from the actual average fill (``avg_px_open``) is
    checked on every completed bar; it cancels open orders and closes reduce-only,
    latching until flat with nothing pending. A net position without a strategy
    position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, no same-side adds,
    close-then-open reversal, avg_px_open stop and exit latch.
    """

    _SOURCES = {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: QuadMaTrendScalperConfig) -> None:
        super().__init__(config)
        if config.source not in self._SOURCES:
            raise ValueError("Unsupported bar source")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._initialize_indicators()

    def _initialize_indicators(self) -> None:
        self._ma1 = _MovingAverage(int(self.config.fast_length), self.config.exponential)
        self._ma2 = _MovingAverage(int(self.config.slow_length), self.config.exponential)
        self._ma3 = _MovingAverage(int(self.config.long_length1), self.config.long_exponential)
        ma4_length = int(self.config.long_length2 if self.config.long_exponential else self.config.long_length1)
        self._ma4 = _MovingAverage(ma4_length, self.config.long_exponential)
        self._previous_ma1: float | None = None
        self._previous_ma2: float | None = None
        self._previous_ma3: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_entry, long_exit, short_entry, short_exit = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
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
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if (is_long and long_exit) or (is_short and short_exit):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        source = self._source(bar, self.config.source)
        values = (
            self._ma1.update(source),
            self._ma2.update(source),
            self._ma3.update(source),
            self._ma4.update(source),
        )
        ma1, ma2, ma3, ma4 = values
        signals = (False, False, False, False)
        if ma1 is not None and ma2 is not None and ma3 is not None and ma4 is not None:
            signals = _signal_flags(
                (self._previous_ma1, self._previous_ma2, self._previous_ma3),
                (ma1, ma2, ma3, ma4),
            )
        if ma1 is not None:
            self._previous_ma1 = ma1
        if ma2 is not None:
            self._previous_ma2 = ma2
        if ma3 is not None:
            self._previous_ma3 = ma3
        return signals

    @staticmethod
    def _source(bar: Bar, source: str) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        return {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + close + close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }[source]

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._initialize_indicators()
        self._exit_pending = False
        self._deferred_entry = None
