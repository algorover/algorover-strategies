from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from math import fsum

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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


STRATEGY_SLUG = "kama-trend-tracking"
SOURCE_TYPES = frozenset({"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"})
SIGNAL_MODES = frozenset({"trend", "crossing"})


def select_source(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    source_type: str,
) -> float:
    """Return the Pine-compatible source value selected by configuration."""
    if source_type == "close":
        return close
    if source_type == "high":
        return high
    if source_type == "low":
        return low
    if source_type == "open":
        return open_price
    if source_type == "hl2":
        return (high + low) / 2.0
    if source_type == "hlc3":
        return (high + low + close) / 3.0
    if source_type == "hlcc4":
        return (high + low + close + close) / 4.0
    if source_type == "ohlc4":
        return (open_price + high + low + close) / 4.0
    raise ValueError(f"Unsupported source_type: {source_type}")


class PineKamaState:
    """Reproduce the FMZ Pine v3 KAMA recurrence without extension indicators.

    The source controls efficiency-ratio inputs, while the recurrence target is
    always HL2. The source formula intentionally compares src[1] with
    src[length], matching the supplied script rather than textbook KAMA.
    """

    def __init__(self, length: int, fast_period: int, slow_period: int) -> None:
        if min(length, fast_period, slow_period) < 1:
            raise ValueError("KAMA periods must be positive")
        self.length = length
        self.fast_period = fast_period
        self.slow_period = slow_period
        self._sources: deque[float] = deque(maxlen=length + 1)
        self.value: float | None = None
        self.previous: float | None = None

    def update(self, *, source: float, bid: float) -> float | None:
        """Update from one completed bar and return the current KAMA when ready."""
        self._sources.append(source)
        if len(self._sources) < self.length + 1:
            return None

        values = tuple(self._sources)
        volatility = fsum(abs(values[index] - values[index - 1]) for index in range(1, len(values)))
        change = abs(values[-2] - values[0])
        efficiency_ratio = change / volatility if volatility != 0.0 else 0.0
        fast_sc = 2.0 / (self.fast_period + 1.0)
        slow_sc = 2.0 / (self.slow_period + 1.0)
        smoothing = (efficiency_ratio * (fast_sc - slow_sc) + slow_sc) ** 2

        self.previous = self.value
        prior = self.value if self.value is not None else 0.0
        self.value = prior + smoothing * (bid - prior)
        return self.value

    def reset(self) -> None:
        """Clear all recurrence and source history."""
        self._sources.clear()
        self.value = None
        self.previous = None


def signal_direction(
    *,
    close: float,
    kama: float,
    previous_kama: float | None,
    signal_mode: str,
    allow_long: bool,
    allow_short: bool,
) -> str | None:
    """Return the FMZ entry direction for a completed bar."""
    if signal_mode == "trend":
        long_signal = close > kama
        short_signal = close < kama
    elif signal_mode == "crossing":
        if previous_kama is None:
            return None
        long_signal = kama > previous_kama
        short_signal = kama < previous_kama
    else:
        raise ValueError(f"Unsupported signal_mode: {signal_mode}")

    if long_signal and allow_long:
        return "long"
    if short_signal and allow_short:
        return "short"
    return None


def position_action(*, direction: str | None, is_long: bool, is_short: bool) -> str | None:
    """Map the signal and current net position to an entry or reversal action."""
    if direction == "long" and not is_long:
        return "reverse_long" if is_short else "enter_long"
    if direction == "short" and not is_short:
        return "reverse_short" if is_long else "enter_short"
    return None


class KamaTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the supplied FMZ KAMA strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    kama_length: PositiveInt = 3
    fast_period: PositiveInt = 2
    slow_period: PositiveInt = 30
    source_type: str = "close"
    signal_mode: str = "trend"
    allow_long: bool = True
    allow_short: bool = True
    from_year: PositiveInt = 1900
    from_month: PositiveInt = 1
    from_day: PositiveInt = 1
    to_year: PositiveInt = 2100
    to_month: PositiveInt = 12
    to_day: PositiveInt = 31
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class KamaTrendTracking(Strategy):
    """Trade price/KAMA trend state or KAMA direction on completed source bars.

    The source's ``capital_percent`` (100% of balance) is mapped to managed
    ``order_fraction`` 1.0 at leverage 1 with a 1.0 envelope, so new entries are
    rejected while current equity is below initial_capital.

    Managed runtime: opening orders go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KamaTrendTrackingConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.kama = PineKamaState(
            length=config.kama_length,
            fast_period=config.fast_period,
            slow_period=config.slow_period,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        if self.config.source_type not in SOURCE_TYPES:
            raise ValueError(f"Unsupported source_type: {self.config.source_type}")
        if self.config.signal_mode not in SIGNAL_MODES:
            raise ValueError(f"Unsupported signal_mode: {self.config.signal_mode}")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        try:
            start = datetime(
                self.config.from_year,
                self.config.from_month,
                self.config.from_day,
                tzinfo=timezone.utc,
            )
            end = datetime(
                self.config.to_year,
                self.config.to_month,
                self.config.to_day,
                23,
                59,
                tzinfo=timezone.utc,
            )
        except ValueError as exc:
            raise ValueError(f"Invalid trading date boundary: {exc}") from exc
        if start >= end:
            raise ValueError("Trading start must be earlier than trading end")
        required = self.config.bar_type.spec.timedelta * (self.config.kama_length + 1)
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
            self._update_kama(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        kama = self._update_kama(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if kama is None or self._has_pending_orders() or not self._inside_trading_window(bar):
            return
        action = position_action(
            direction=self._direction(bar, kama), is_long=is_long, is_short=is_short,
        )
        if action is None:
            return
        side = OrderSide.BUY if action.endswith("long") else OrderSide.SELL
        close = bar.close.as_double()
        if action.startswith("reverse"):
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _direction(self, bar: Bar, kama: float) -> str | None:
        return signal_direction(
            close=bar.close.as_double(),
            kama=kama,
            previous_kama=self.kama.previous,
            signal_mode=self.config.signal_mode,
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )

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
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _update_kama(self, bar: Bar) -> float | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = select_source(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            source_type=self.config.source_type,
        )
        return self.kama.update(source=source, bid=(high + low) / 2.0)

    def _inside_trading_window(self, bar: Bar) -> bool:
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        start = datetime(
            self.config.from_year,
            self.config.from_month,
            self.config.from_day,
            tzinfo=timezone.utc,
        )
        end = datetime(
            self.config.to_year,
            self.config.to_month,
            self.config.to_day,
            23,
            59,
            tzinfo=timezone.utc,
        )
        return start < timestamp < end

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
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
        self.kama.reset()
        self._exit_pending = False
        self._deferred_entry = None
