from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "reversal-trend-dynamic-stop-loss-combo"


def reversal_transition(
    previous: int,
    *,
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
) -> int:
    """Return the persistent 123-reversal state for a completed bar."""
    if (
        close_two_bars_ago < previous_close
        and close > previous_close
        and fast < slow
        and fast > level
    ):
        return 1
    if (
        close_two_bars_ago > previous_close
        and close < previous_close
        and fast > slow
        and fast < level
    ):
        return -1
    return previous


def kase_direction(close: float, stop_price: float) -> int:
    """Match the Pine Kase Dev Stops comparison for a completed bar."""
    return -1 if close < stop_price else 1


def combined_signal(reversal: int, kase: int, reverse: bool = False) -> int:
    """Combine agreeing component states and optionally invert the result."""
    signal = reversal if reversal == kase else 0
    return -signal if reverse else signal


def _sma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def _population_stdev(values: list[float], length: int) -> float | None:
    mean = _sma(values, length)
    if mean is None:
        return None
    variance = sum((value - mean) ** 2 for value in values[-length:]) / length
    return sqrt(variance)


def _wma_three(values: list[float]) -> float | None:
    if len(values) < 3:
        return None
    first, second, third = values[-3:]
    return (first + 2.0 * second + 3.0 * third) / 6.0


class ComboSignalState:
    """Incrementally reproduce the Pine indicators and their persistent state."""

    def __init__(
        self,
        *,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        kds_length: int,
        kds_level: int,
        reverse: bool,
    ) -> None:
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.kds_length = kds_length
        self.kds_level = kds_level
        self.reverse = reverse
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.closes: list[float] = []
        self.true_ranges: list[float] = []
        self.fast_raw: list[float] = []
        self.fast_values: list[float] = []
        self.range_differences: list[float] = []
        self.two_bar_ranges: list[float] = []
        self.upper_candidates: list[list[float]] = [[], [], [], []]
        self.lower_candidates: list[list[float]] = [[], [], [], []]
        self.atr: float | None = None
        self.reversal_position = 0

    def update(self, *, high: float, low: float, close: float) -> int | None:
        """Consume one completed bar and return a signal once all inputs are ready."""
        previous_close = self.closes[-1] if self.closes else None
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        self.true_ranges.append(true_range)
        self._update_atr(true_range)

        fast = self._update_stochastic(close)
        slow = _sma(self.fast_values, self.d_length)
        if fast is not None and slow is not None and len(self.closes) >= 3:
            self.reversal_position = reversal_transition(
                self.reversal_position,
                close_two_bars_ago=self.closes[-3],
                previous_close=self.closes[-2],
                close=close,
                fast=fast,
                slow=slow,
                level=self.level,
            )

        stop_price = self._update_kase_stop(high=high, low=low)
        if stop_price is None:
            return None
        return combined_signal(
            self.reversal_position,
            kase_direction(close, stop_price),
            self.reverse,
        )

    def _update_atr(self, true_range: float) -> None:
        if self.atr is None:
            seed = _sma(self.true_ranges, self.kds_length)
            if seed is not None:
                self.atr = seed
            return
        self.atr = ((self.kds_length - 1) * self.atr + true_range) / self.kds_length

    def _update_stochastic(self, close: float) -> float | None:
        if len(self.highs) < self.length:
            return None
        highest = max(self.highs[-self.length:])
        lowest = min(self.lows[-self.length:])
        denominator = highest - lowest
        raw = 0.0 if denominator == 0.0 else 100.0 * (close - lowest) / denominator
        self.fast_raw.append(raw)
        fast = _sma(self.fast_raw, self.k_smoothing)
        if fast is not None:
            self.fast_values.append(fast)
        return fast

    def _update_kase_stop(self, *, high: float, low: float) -> float | None:
        if len(self.highs) >= 2:
            self.two_bar_ranges.append(
                max(self.highs[-2:]) - min(self.lows[-2:]),
            )
        if len(self.highs) <= self.kds_length or self.atr is None or self.atr == 0.0:
            return None
        scale = self.atr * sqrt(self.kds_length)
        rwh = (high - self.lows[-1 - self.kds_length]) / scale
        rwl = (self.highs[-1 - self.kds_length] - low) / scale
        self.range_differences.append(rwh - rwl)
        pk = _wma_three(self.range_differences)
        avtr = _sma(self.two_bar_ranges, 20)
        standard_deviation = _population_stdev(self.two_bar_ranges, 20)
        if pk is None or avtr is None or standard_deviation is None:
            return None

        for index, multiplier in enumerate((0.0, 1.0, 2.0, 3.0)):
            self.upper_candidates[index].append(high - avtr - multiplier * standard_deviation)
            self.lower_candidates[index].append(low + avtr + multiplier * standard_deviation)
        selected = self.kds_level - 1
        if len(self.upper_candidates[selected]) < 20:
            return None
        if pk > 0.0:
            return max(self.upper_candidates[selected][-20:])
        return min(self.lower_candidates[selected][-20:])


class ReversalTrendDynamicStopLossComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the 123 reversal and Kase Dev Stops combination."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    kds_length: PositiveInt = 30
    kds_level: PositiveInt = 4
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ReversalTrendDynamicStopLossCombo(Strategy):
    """Trade only when the persistent reversal and Kase stop states agree.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. Openings are sized by the shared
      capital-fraction decision against the Runtime exposure snapshot (legacy
      ``notional_fraction`` 1.0 = ``leverage`` 1 x ``order_fraction`` 1.0 of initial
      capital, no longer free balance). Reversals no longer submit one order sized as
      the new position plus the open quantity: they close reduce-only first and open
      only after ``on_position_closed`` proves the account flat. The Kase stop only
      drives the signal, so a ``stop_loss_pct`` stop from the actual average entry
      price is checked on completed bars; a breach cancels open orders and closes
      reduce-only through a persistent latch until flat with nothing pending.
    """

    def __init__(self, config: ReversalTrendDynamicStopLossComboConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self._signal_state = ComboSignalState(
            length=config.length,
            k_smoothing=config.k_smoothing,
            d_length=config.d_length,
            level=float(config.level),
            kds_length=config.kds_length,
            kds_level=config.kds_level,
            reverse=config.reverse,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        if not 1 <= self.config.kds_level <= 4:
            raise ValueError("kds_level must be between 1 and 4")
        if self.config.kds_length < 2:
            raise ValueError("kds_length must be at least 2")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.order_fraction > 1.0 or self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        required_bars = max(
            self.config.length + self.config.k_smoothing + self.config.d_length - 2,
            self.config.kds_length + 22,
        )
        required = self.config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_state(bar)
        self._apply_direction(
            signal, bar.high.as_double(), bar.low.as_double(), bar.close.as_double(),
        )

    def _update_state(self, bar: Bar) -> int | None:
        return self._signal_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    # --- Strategy Refactor V3 managed execution ---------------------------------------

    def _apply_direction(
        self, desired: int | None, high: float, low: float, close: float,
    ) -> None:
        """Run the loss exit and latch, then converge on ``desired``.

        ``desired`` is 1 (long), -1 (short), 0 (flat) or ``None`` (hold). Flips close
        reduce-only first and defer the new entry until ``on_position_closed`` proves the
        account flat with nothing pending; the new side is never sized while the old one
        is open.
        """
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if desired is None or self._has_pending():
            return
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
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

        Returns True while the exit is still in progress; no entry happens on this path.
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
        """Percent loss exit from the actual average fill; restart-safe (read from cache)."""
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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._signal_state = ComboSignalState(
            length=self.config.length,
            k_smoothing=self.config.k_smoothing,
            d_length=self.config.d_length,
            level=float(self.config.level),
            kds_length=self.config.kds_length,
            kds_level=self.config.kds_level,
            reverse=self.config.reverse,
        )
        self._exit_pending = False
        self._deferred_entry = None
