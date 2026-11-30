from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-crossover-trend-strategy"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


def crossed_above(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def crossed_below(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""
    return previous_left >= previous_right and left < right


def entry_signal(
    previous_price: float,
    price: float,
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    session_open: bool,
) -> str | None:
    """Return LONG, SHORT, or no entry from the two original Pine conditions."""
    if not session_open:
        return None
    if crossed_above(previous_fast, previous_slow, fast, slow) or (
        crossed_above(previous_price, previous_fast, price, fast) and fast > slow
    ):
        return "LONG"
    if crossed_below(previous_fast, previous_slow, fast, slow) or (
        crossed_below(previous_price, previous_fast, price, fast) and fast < slow
    ):
        return "SHORT"
    return None


def exit_triggered(
    position: str,
    high: float,
    low: float,
    entry_price: float,
    apex: float,
    take_profit_distance: float,
    stop_distance: float,
    use_trailing_stop: bool,
) -> bool:
    """Evaluate the original bar-high and bar-low exit conditions."""
    if position == "LONG":
        trailing_hit = use_trailing_stop and low <= apex - stop_distance
        return trailing_hit or high >= entry_price + take_profit_distance
    if position == "SHORT":
        trailing_hit = use_trailing_stop and high >= apex + stop_distance
        return trailing_hit or low <= entry_price - take_profit_distance
    return False


class _ZeroLagEma:
    """Calculate EMA1 plus the difference between EMA1 and EMA2."""

    def __init__(self, period: int) -> None:
        self.first = ExponentialMovingAverage(period)
        self.second = ExponentialMovingAverage(period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.first.initialized and self.second.initialized

    def update_raw(self, value: float) -> None:
        self.first.update_raw(value)
        self.second.update_raw(self.first.value)
        self.value = self.first.value + (self.first.value - self.second.value)

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()
        self.value = 0.0


class DualEmaCrossoverTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual zero-lag EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 20
    take_profit_pips: PositiveFloat = 55.0
    stop_loss_pips: PositiveFloat = 11.0
    use_trading_session: bool = True
    trading_session: str = "0400-1500"
    use_trailing_stop: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000751
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


class DualEmaCrossoverTrendStrategy(Strategy):
    """Bar-based migration of FMZ strategy 437017.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. The source's netting reversal (base plus open quantity
    in one order) is replaced by a reduce-only close first; the new side opens only after
    ``on_position_closed`` proves the account flat with no pending orders. The source
    take-profit and optional trailing stop are kept and now latch; the added
    ``stop_loss_pct`` loss exit (not in the source) is an always-on backstop from the
    actual average fill, so disabling the trailing stop never leaves a position without a
    loss exit.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    ``order_quantity``; close-then-open reversal; stop_loss_pct backstop and exit latch.
    """

    def __init__(self, config: DualEmaCrossoverTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._session_start, self._session_end = self._parse_session(config.trading_session)
        self.instrument: Instrument | None = None
        self.fast = _ZeroLagEma(config.fast_length)
        self.slow = _ZeroLagEma(config.slow_length)
        self.previous_price: float | None = None
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.tracked_position = "FLAT"
        self.entry_price: float | None = None
        self.apex: float | None = None

    @staticmethod
    def _parse_session(value: str) -> tuple[int, int]:
        """Parse HHMM-HHMM into minute offsets from midnight."""
        try:
            start_text, end_text = value.split("-", maxsplit=1)
            start = int(start_text[:2]) * 60 + int(start_text[2:])
            end = int(end_text[:2]) * 60 + int(end_text[2:])
        except (TypeError, ValueError) as exc:
            raise ValueError("Trading session must use HHMM-HHMM format") from exc
        if len(start_text) != 4 or len(end_text) != 4 or not 0 <= start < 1440 or not 0 <= end < 1440:
            raise ValueError("Trading session must contain valid UTC times")
        return start, end

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.fast.update_raw(price)
        self.slow.update_raw(price)
        if not self.fast.initialized or not self.slow.initialized:
            return

        fast = self.fast.value
        slow = self.slow.value
        previous_price = self.previous_price
        previous_fast = self.previous_fast
        previous_slow = self.previous_slow
        self.previous_price = price
        self.previous_fast = fast
        self.previous_slow = slow
        if not trade or previous_price is None or previous_fast is None or previous_slow is None:
            return

        position = self._position()
        self._update_lifecycle(position, price, high, low)
        blocked, is_long, is_short = self._guard(bar)
        if blocked:
            return
        if not (is_long or is_short):
            position = "FLAT"
        if self._has_pending():
            return
        if position != "FLAT" and self._should_exit(position, high, low):
            self._latch_exit(True)
            return

        signal = entry_signal(
            previous_price,
            price,
            previous_fast,
            previous_slow,
            fast,
            slow,
            self._session_open(bar.ts_event),
        )
        if signal is not None and signal != position:
            side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
            self._route(side, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _route(self, side: OrderSide | None, close: float, *, is_long: bool, is_short: bool) -> None:
        """Enter when flat; for an opposite side close reduce-only first and defer the entry."""
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _guard(self, bar: Bar) -> tuple[bool, bool, bool]:
        """Run the stop/latch path. Returns (blocked, is_long, is_short)."""
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return True, is_long, is_short
            return False, False, False
        return False, is_long, is_short

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _update_lifecycle(self, position: str, price: float, high: float, low: float) -> None:
        if position != self.tracked_position:
            self.entry_price = price if position != "FLAT" else None
            self.apex = high if position == "LONG" else low if position == "SHORT" else None
            self.tracked_position = position
        elif position == "LONG" and self.apex is not None:
            self.apex = max(self.apex, high)
        elif position == "SHORT" and self.apex is not None:
            self.apex = min(self.apex, low)

    def _should_exit(self, position: str, high: float, low: float) -> bool:
        assert self.instrument is not None
        assert self.entry_price is not None
        assert self.apex is not None
        pip_size = self.instrument.price_increment.as_double() * 10.0
        return exit_triggered(
            position,
            high,
            low,
            self.entry_price,
            self.apex,
            self.config.take_profit_pips * pip_size,
            self.config.stop_loss_pips * pip_size,
            self.config.use_trailing_stop,
        )

    def _session_open(self, timestamp_ns: int) -> bool:
        if not self.config.use_trading_session:
            return True
        current = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=timezone.utc)
        minute = current.hour * 60 + current.minute
        if self._session_start <= self._session_end:
            return self._session_start <= minute < self._session_end
        return minute >= self._session_start or minute < self._session_end

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._deferred_entry = None
        self.fast.reset()
        self.slow.reset()
        self.previous_price = None
        self.previous_fast = None
        self.previous_slow = None
        self.tracked_position = "FLAT"
        self.entry_price = None
        self.apex = None
