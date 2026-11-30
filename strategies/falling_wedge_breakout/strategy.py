from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "falling-wedge-breakout"


@dataclass(frozen=True)
class _WedgeSignal:
    """Return structure for one completed bar of wedge analysis."""

    breakout: bool
    upper_line: float | None
    lower_line: float | None


class _FallingWedgeSignals:
    """Reproduce confirmed Pine pivots, trend lines, and close crossover signals."""

    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self._pivot_highs: deque[tuple[float, int]] = deque(maxlen=2)
        self._pivot_lows: deque[tuple[float, int]] = deque(maxlen=2)
        self._bar_index = -1
        self._previous_close: float | None = None
        self._previous_upper: float | None = None

    def update(self, high: float, low: float, close: float) -> _WedgeSignal:
        self._bar_index += 1
        self._highs.append(high)
        self._lows.append(low)
        self._confirm_pivots()

        upper: float | None = None
        lower: float | None = None
        breakout = False
        if len(self._pivot_highs) == 2 and len(self._pivot_lows) == 2:
            older_high, newer_high = self._pivot_highs
            older_low, newer_low = self._pivot_lows
            upper_slope = self._slope(older_high, newer_high)
            lower_slope = self._slope(older_low, newer_low)
            upper = self._project(older_high, upper_slope)
            lower = self._project(older_low, lower_slope)
            falling_wedge = (
                newer_high[0] < older_high[0]
                and newer_low[0] < older_low[0]
                and upper_slope < lower_slope
                and upper_slope < 0.0
                and lower_slope < 0.0
            )
            crossed = (
                self._previous_close is not None
                and self._previous_upper is not None
                and self._previous_close <= self._previous_upper
                and close > upper
            )
            breakout = falling_wedge and crossed

        self._previous_close = close
        self._previous_upper = upper
        return _WedgeSignal(breakout=breakout, upper_line=upper, lower_line=lower)

    def _confirm_pivots(self) -> None:
        if len(self._highs) < self._window:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        pivot_index = self._bar_index - self._right
        other_highs = highs[:center] + highs[center + 1 :]
        other_lows = lows[:center] + lows[center + 1 :]
        if highs[center] >= max(other_highs):
            self._pivot_highs.append((highs[center], pivot_index))
        if lows[center] <= min(other_lows):
            self._pivot_lows.append((lows[center], pivot_index))

    @staticmethod
    def _slope(older: tuple[float, int], newer: tuple[float, int]) -> float:
        return (newer[0] - older[0]) / (newer[1] - older[1])

    def _project(self, older: tuple[float, int], slope: float) -> float:
        return older[0] + slope * (self._bar_index - older[1])

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._pivot_highs.clear()
        self._pivot_lows.clear()
        self._bar_index = -1
        self._previous_close = None
        self._previous_upper = None


class FallingWedgeBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 5
    pivot_right: PositiveInt = 5
    take_profit_percent: PositiveFloat = 20.0
    stop_loss_percent: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77
    warmup_days: PositiveInt = 30


class FallingWedgeBreakout(Strategy):
    """Enter long on a confirmed falling-wedge upper-line breakout.

    FMZ 483089 uses daily bars, confirmed pivots, and a close crossover above the
    projected upper trend line. The fixed stop and limit are anchored to the
    signal close. Bar high/low touches trigger market exits in this bar-based port.

    Managed runtime contract: one long netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1 BTC maps to ``order_fraction`` 0.6392 at the benchmark-window
    median close). A stop or limit touch cancels orders and latches reduce-only
    closes until actually flat. A long found without an entry reference (e.g.
    after a restart) re-anchors both levels on the actual average fill, or is
    closed reduce-only without a fill price.
    """

    def __init__(self, config: FallingWedgeBreakoutConfig) -> None:
        super().__init__(config)
        if config.pivot_left > 20 or config.pivot_right > 20:
            raise ValueError("pivot_left and pivot_right must be <= 20")
        if config.take_profit_percent > 100.0:
            raise ValueError("take_profit_percent must be <= 100")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in [0.1, 100)")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _FallingWedgeSignals(
            int(config.pivot_left),
            int(config.pivot_right),
        )
        self._entry_reference_price: float | None = None
        self._exit_pending = False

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
        signal = self._advance(bar)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (is_long or is_short) and self._entry_reference_price is None and not self._exit_pending:
            self._recover_reference(is_long)
        if self._exit_pending or is_short or (is_long and self._bracket_hit(high, low)):
            self._run_exit_latch(is_long, is_short)
            return

        # Pine refreshes buyPrice and its bracket even when pyramiding rejects a repeated entry.
        if is_long and signal.breakout:
            self._entry_reference_price = close
            return

        if self._has_pending():
            return
        if not is_long and self._entry_reference_price is not None:
            self._entry_reference_price = None
        if is_long or not signal.breakout:
            return

        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_reference_price = close

    def _bracket_hit(self, high: float, low: float) -> bool:
        """Stop and limit from the entry reference, compared scaled by 100."""
        reference = self._entry_reference_price
        if reference is None or reference <= 0.0:
            return True
        stop_pct = float(self.config.stop_loss_percent)
        take_pct = float(self.config.take_profit_percent)
        return low * 100.0 <= reference * (100.0 - stop_pct) or high * 100.0 >= reference * (100.0 + take_pct)

    def _recover_reference(self, is_long: bool) -> None:
        """Re-anchor a position without entry state on the actual fill; fail closed otherwise."""
        average = self._average_fill()
        if is_long and average > 0.0:
            self._entry_reference_price = average
        else:
            self._exit_pending = True

    def _advance(self, bar: Bar) -> _WedgeSignal:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._entry_reference_price = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    # --------------------------------------------------------------- openings

    def _qty(self, price: float) -> Quantity | None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._entry_reference_price = None
        self._exit_pending = False
