from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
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

STRATEGY_SLUG = "reversal-dynamic-pivot-points"


def _reversal_direction(
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
) -> int:
    """Return the current 123-reversal event, or zero when no event occurs."""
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
    return 0


def _combined_direction(reversal: int, pivot: int, reverse: bool) -> int:
    """Match Pine's aligned-signal gate and optional direction reversal."""
    direction = reversal if reversal == pivot else 0
    return -direction if reverse else direction


class _ReversalTracker:
    """Track Pine Stochastic SMA values and its persistent reversal state."""

    def __init__(self, length: int, k_smoothing: int, d_length: int, level: float) -> None:
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self._closes: deque[float] = deque(maxlen=max(length, 3))
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._raw_k: deque[float] = deque(maxlen=k_smoothing)
        self._fast_k: deque[float] = deque(maxlen=d_length)
        self.position = 0

    def update(self, high: float, low: float, close: float) -> int:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) < self.length:
            return self.position

        highest = max(self._highs)
        lowest = min(self._lows)
        if highest == lowest:
            return self.position

        self._raw_k.append(100.0 * (close - lowest) / (highest - lowest))
        if len(self._raw_k) < self.k_smoothing:
            return self.position

        fast = sum(self._raw_k) / self.k_smoothing
        self._fast_k.append(fast)
        if len(self._fast_k) < self.d_length or len(self._closes) < 3:
            return self.position

        slow = sum(self._fast_k) / self.d_length
        event = _reversal_direction(
            self._closes[-3],
            self._closes[-2],
            close,
            fast,
            slow,
            self.level,
        )
        if event != 0:
            self.position = event
        return self.position

    def reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_k.clear()
        self._fast_k.clear()
        self.position = 0


class _DailyPivotTracker:
    """Track floor pivots from the latest completed daily bar."""

    def __init__(self) -> None:
        self.support: float | None = None
        self.resistance: float | None = None
        self.position = 0

    def update_daily(self, high: float, low: float, close: float) -> None:
        pivot = (high + low + close) / 3.0
        self.support = pivot - (high - pivot)
        self.resistance = pivot + (pivot - low)

    def update_signal(self, close: float) -> int:
        if self.support is None or self.resistance is None:
            return self.position
        if close > self.resistance:
            self.position = 1
        elif close < self.support:
            self.position = -1
        return self.position

    def reset(self) -> None:
        self.support = None
        self.resistance = None
        self.position = 0


class ReversalDynamicPivotPointsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveInt = 50
    reverse: bool = False
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class ReversalDynamicPivotPoints(Strategy):
    """Combine a persistent 123 reversal with prior-day floor pivots.

    FMZ strategy 434678 runs on one-hour bars. Its reversal and daily-pivot
    components each retain their most recent non-zero direction. A position is
    held only while both retained directions agree; disagreement closes it.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. Openings are sized by the shared
      capital-fraction decision against the Runtime exposure snapshot (legacy
      ``notional_fraction`` 0.3 = ``leverage`` x ``order_fraction``). The source
      defines no stop-loss, so a ``stop_loss_pct`` stop from the actual average entry
      price is checked on completed signal bars; a breach cancels open orders and
      closes reduce-only through a persistent latch until flat with nothing pending.
      Flips close first and open only after ``on_position_closed`` proves the account
      flat.
    """

    def __init__(self, config: ReversalDynamicPivotPointsConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_daily_bar_type()
        self._reversal = _ReversalTracker(
            int(config.length),
            int(config.k_smoothing),
            int(config.d_length),
            float(config.level),
        )
        self._pivot = _DailyPivotTracker()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _resolve_daily_bar_type(self) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{self.config.daily_bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None
        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is None:
            self.request_bars(self.daily_bar_type, start=start)
            self.subscribe_bars(self.daily_bar_type)
        else:
            self.subscribe_bars(self.daily_composite_bar_type)
            self.request_aggregated_bars([self.daily_composite_bar_type], start=start)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_daily_bar(data):
            self._update_daily(data)
        elif data.bar_type == self.signal_bar_type:
            self._update_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if self._is_daily_bar(bar):
            self._update_daily(bar)
        elif bar.bar_type == self.signal_bar_type:
            self._update_signal(bar, trade=True)

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite_bar_type is not None and bar.bar_type == self.daily_composite_bar_type

    def _update_daily(self, bar: Bar) -> None:
        self._pivot.update_daily(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _update_signal(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        reversal = self._reversal.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        pivot = self._pivot.update_signal(close)
        direction = _combined_direction(reversal, pivot, self.config.reverse)
        if not trade:
            return
        self._apply_direction(direction, bar.high.as_double(), bar.low.as_double(), close)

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
        self.unsubscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is None:
            self.unsubscribe_bars(self.daily_bar_type)
        else:
            self.unsubscribe_bars(self.daily_composite_bar_type)

    def on_reset(self) -> None:
        self._reversal.reset()
        self._pivot.reset()
        self._exit_pending = False
        self._deferred_entry = None
