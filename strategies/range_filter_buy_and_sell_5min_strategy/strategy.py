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


class PineEma:
    """Calculate a Pine-style EMA seeded by a complete simple-average window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one value and return the EMA after its seed window is complete."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class RangeFilter:
    """Reproduce the source two-stage smooth range and stateful range filter."""

    def __init__(self, period: int, multiplier: float) -> None:
        self.first_ema = PineEma(period)
        self.second_ema = PineEma(period * 2 - 1)
        self.multiplier = multiplier
        self.previous_source: float | None = None
        self.filtered: float | None = None
        self.upward = 0
        self.downward = 0

    def update(self, source: float) -> tuple[float, int, int] | None:
        """Return ``(filtered_value, upward_count, downward_count)`` when ready."""
        change = None if self.previous_source is None else abs(source - self.previous_source)
        self.previous_source = source
        average_range = self.first_ema.update(change)
        smooth_range = self.second_ema.update(average_range)
        if smooth_range is None:
            return None

        smooth_range *= self.multiplier
        previous_filter = self.filtered if self.filtered is not None else 0.0
        if source > previous_filter:
            filtered = previous_filter if source - smooth_range < previous_filter else source - smooth_range
        else:
            filtered = previous_filter if source + smooth_range > previous_filter else source + smooth_range
        if filtered > previous_filter:
            self.upward += 1
            self.downward = 0
        elif filtered < previous_filter:
            self.upward = 0
            self.downward += 1
        self.filtered = filtered
        return filtered, self.upward, self.downward


def select_source(
    source_name: str,
    open_price: float,
    high: float,
    low: float,
    close: float,
    use_heikin_ashi: bool,
) -> float:
    """Return the selected Pine price source for one completed bar."""
    if use_heikin_ashi:
        open_price = high = low = close = (open_price + high + low + close) / 4.0
    sources = {
        "close": close,
        "high": high,
        "low": low,
        "open": open_price,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close + close) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[source_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported source: {source_name}") from exc


@dataclass(frozen=True)
class SignalDecision:
    """Represent an entry direction emitted by one completed source bar."""

    direction: str | None


class SignalEngine:
    """Evaluate the source range-filter direction flip without extra filters."""

    def __init__(self, sampling_period: int, range_multiplier: float) -> None:
        self.filter = RangeFilter(sampling_period, range_multiplier)
        self.previous_source: float | None = None
        self.condition_state = 0

    def update(self, source: float) -> SignalDecision:
        """Return a reversal signal for one completed source bar."""
        previous_source = self.previous_source
        self.previous_source = source
        result = self.filter.update(source)
        if result is None or previous_source is None:
            return SignalDecision(None)

        filtered, upward, downward = result
        long_raw = source > filtered and source != previous_source and upward > 0
        short_raw = source < filtered and source != previous_source and downward > 0
        previous_state = self.condition_state
        if long_raw:
            self.condition_state = 1
        elif short_raw:
            self.condition_state = -1
        if long_raw and previous_state == -1:
            return SignalDecision("LONG")
        if short_raw and previous_state == 1:
            return SignalDecision("SHORT")
        return SignalDecision(None)


def risk_exit_triggered(
    side: str,
    entry_price: float,
    high: float,
    low: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> bool:
    """Return whether a completed bar touched the source stop or profit level."""
    stop_fraction = stop_loss_pct / 100.0
    take_fraction = take_profit_pct / 100.0
    if side == "LONG":
        return low <= entry_price * (1.0 - stop_fraction) or high >= entry_price * (1.0 + take_fraction)
    if side == "SHORT":
        return high >= entry_price * (1.0 + stop_fraction) or low <= entry_price * (1.0 - take_fraction)
    raise ValueError(f"Unsupported position side: {side}")


STRATEGY_SLUG = "range-filter-buy-and-sell-5min-strategy"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.loss_exit_pct < 100.0:
        raise ValueError("loss_exit_pct must be at least 0.1 and below 100")
    if config.stop_loss_pct < 0.1:
        raise ValueError("stop_loss_pct must be at least 0.1")


class RangeFilterBuyAndSell5MinStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 368724 four-hour strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    source: str = "close"
    use_heikin_ashi: bool = False
    sampling_period: PositiveInt = 50
    range_multiplier: PositiveFloat = 3.0
    use_stop_loss: bool = False
    stop_loss_pct: PositiveFloat = 100.0
    take_profit_pct: PositiveFloat = 1.5
    loss_exit_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 26
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00088


class RangeFilterBuyAndSell5MinStrategy(Strategy):
    """Bar-based migration of the FMZ range-filter reversal strategy.

    Strategy Refactor V3 (2026-09-26): the legacy fixed ``trade_size`` of 1 HYPE is
    mapped to ``order_fraction`` = 1 x median daily HYPEUSDT close 61.133 USDT
    (2026-05-22..2026-08-19) / (initial_capital 100000 x leverage 1) and every opening
    order goes through the shared managed capital-fraction decision with the Runtime
    exposure snapshot. An opposite signal closes reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders.
    The source stop/take-profit stays optional (``use_stop_loss``, preset off, 100%
    stop); the added always-on ``loss_exit_pct`` closes reduce-only when a completed bar
    breaches that percentage from the actual average entry price. Every exit latches
    (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: RangeFilterBuyAndSell5MinStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 4 * 60 * 60:
            raise ValueError("bar_type must use the source four-hour timeframe")
        select_source(config.source, 1.0, 1.0, 1.0, 1.0, config.use_heikin_ashi)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signals = self._new_signal_engine()
        self.entry_price: float | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Build a fresh signal engine from the immutable configuration."""
        return SignalEngine(
            sampling_period=self.config.sampling_period,
            range_multiplier=self.config.range_multiplier,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self.entry_price = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._exit_for_risk(bar, is_long=is_long):
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Return the (long, short) reversal signals of one completed bar."""
        direction = self._update_signal(bar).direction
        return direction == "LONG", direction == "SHORT"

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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.loss_exit_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update the range filter from one completed source bar."""
        source = select_source(
            source_name=self.config.source,
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            use_heikin_ashi=self.config.use_heikin_ashi,
        )
        return self.signals.update(source)

    def _exit_for_risk(self, bar: Bar, *, is_long: bool) -> bool:
        """Close the current position when an enabled source risk level is touched."""
        if not self.config.use_stop_loss or self.entry_price is None:
            return False
        side = "LONG" if is_long else "SHORT"
        if not risk_exit_triggered(
            side=side,
            entry_price=self.entry_price,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_loss_pct=self.config.stop_loss_pct,
            take_profit_pct=self.config.take_profit_pct,
        ):
            return False
        self.entry_price = None
        self._latch_exit(True)
        return True

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        """Submit one managed market entry and retain its bar-close risk reference."""
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)
        self.entry_price = reference_price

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
        self.signals = self._new_signal_engine()
        self.entry_price = None
