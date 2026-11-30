from __future__ import annotations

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


STRATEGY_SLUG = "double-ma-rsi"
MAX_LEGS = 2


def source_entry_signals(
    *,
    bar_position: int,
    slow_period: int,
    has_long: bool,
    has_short: bool,
    fast_ema: float,
    slow_ema: float,
    close: float,
    previous_rsi: float | None,
    rsi: float,
    overbought: float,
    oversold: float,
) -> tuple[bool, bool]:
    """Return the FMZ long and short entry decisions for one completed bar."""
    if previous_rsi is None or bar_position <= slow_period:
        return False, False
    crossed_above = previous_rsi <= overbought and rsi > overbought
    crossed_below = previous_rsi >= oversold and rsi < oversold
    long_entry = (
        not has_long
        and fast_ema > slow_ema
        and close > max(fast_ema, slow_ema)
        and crossed_above
    )
    short_entry = (
        not has_short
        and fast_ema < slow_ema
        and close < min(fast_ema, slow_ema)
        and crossed_below
    )
    return long_entry, short_entry


def source_exit_signals(
    *,
    fast_ema: float,
    slow_ema: float,
    close: float,
    long_entry_price: float | None,
    short_entry_price: float | None,
    stop_loss_percent: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long profit, short profit, long stop, and short stop decisions."""
    fraction = stop_loss_percent * 0.01
    long_profit = (
        long_entry_price is not None
        and fast_ema < slow_ema
        and close > long_entry_price * (1.0 + fraction)
    )
    short_profit = (
        short_entry_price is not None
        and fast_ema > slow_ema
        and close < short_entry_price * (1.0 - fraction)
    )
    long_stop = (
        long_entry_price is not None
        and close < long_entry_price * (1.0 - fraction)
    )
    short_stop = (
        short_entry_price is not None
        and close > short_entry_price * (1.0 + fraction)
    )
    return long_profit, short_profit, long_stop, short_stop


class _FmzEma:
    """Calculate the source EMA recursively from the first observed value."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _FmzSmoothedAverage:
    """Calculate the FMZ SMA(X, N, 1) recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = (value + (self.period - 1.0) * self.value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None


class _FmzRsi:
    """Calculate the source ratio of smoothed gains to absolute changes."""

    def __init__(self, period: int) -> None:
        self.gains = _FmzSmoothedAverage(period)
        self.changes = _FmzSmoothedAverage(period)
        self.previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        average_gain = self.gains.update(max(change, 0.0))
        average_change = self.changes.update(abs(change))
        self.value = 0.0 if average_change == 0.0 else average_gain / average_change * 100.0
        return self.value

    def reset(self) -> None:
        self.gains.reset()
        self.changes.reset()
        self.previous_close = None
        self.value = None


@dataclass
class _Leg:
    quantity: float = 0.0
    entry_price: float | None = None
    position_id: object | None = None

    @property
    def is_open(self) -> bool:
        return self.quantity > 0.0

    def reset(self) -> None:
        self.quantity = 0.0
        self.entry_price = None
        self.position_id = None


class DoubleMaRsiStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 50
    slow_period: PositiveInt = 300
    rsi_length: PositiveInt = 9
    overbought: PositiveFloat = 70.0
    stop_loss_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.018


class DoubleMaRsiStrategy(Strategy):
    """Bar-close hedging implementation of FMZ strategy 128250.

    Strategy Refactor V3: the source fixed one-contract leg size is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot, one
    decision per leg. At most two legs (one long, one short) exist on the hedging
    account, so ``order_fraction x 2 <= max_total_exposure_fraction`` is validated and
    the snapshot counts the other leg's gross and any reserved opening order. Exits
    reduce-only close the actual leg quantity. The source close-based stop is kept and
    latched per leg: once triggered, that leg keeps closing and cannot re-enter until it
    is flat with nothing pending. After a restart the legs are rebuilt from this
    strategy's cached open positions (``avg_px_open``, quantity, position id) before any
    warmup or entry gate, so no new leg opens on top of an untracked position.
    """

    def __init__(self, config: DoubleMaRsiStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction * MAX_LEGS > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x 2 legs exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be below slow_period")
        if config.overbought >= 100.0:
            raise ValueError("overbought must be below 100")

        self.instrument: Instrument | None = None
        self.fast_ema = _FmzEma(config.fast_period)
        self.slow_ema = _FmzEma(config.slow_period)
        self.rsi = _FmzRsi(config.rsi_length)
        self.bar_position = 0
        self.long_leg = _Leg()
        self.short_leg = _Leg()
        self._pending_actions: dict[object, tuple[str, str]] = {}
        self._pending_legs: set[str] = set()
        self._stop_latched: set[str] = set()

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # Restart safety: adopt this strategy's open hedge positions before any gate so
        # the stop applies to them and no new leg opens on top of an untracked one.
        self._sync_legs_from_cache()
        previous_rsi = self.rsi.value
        self._update_indicators(bar)
        if self.fast_ema.value is None or self.slow_ema.value is None or self.rsi.value is None:
            return

        close = bar.close.as_double()
        long_profit, short_profit, long_stop, short_stop = source_exit_signals(
            fast_ema=self.fast_ema.value,
            slow_ema=self.slow_ema.value,
            close=close,
            long_entry_price=self.long_leg.entry_price,
            short_entry_price=self.short_leg.entry_price,
            stop_loss_percent=self.config.stop_loss_percent,
        )
        if long_stop:
            self._stop_latched.add("long")
        if short_stop:
            self._stop_latched.add("short")
        self._release_stop_latches()
        long_entry, short_entry = source_entry_signals(
            bar_position=self.bar_position,
            slow_period=self.config.slow_period,
            has_long=self._leg_busy("long"),
            has_short=self._leg_busy("short"),
            fast_ema=self.fast_ema.value,
            slow_ema=self.slow_ema.value,
            close=close,
            previous_rsi=previous_rsi,
            rsi=self.rsi.value,
            overbought=self.config.overbought,
            oversold=100.0 - self.config.overbought,
        )

        # Preserve the source command order while keeping the two books independent.
        if long_entry:
            self._submit_entry("long", close)
        if short_entry:
            self._submit_entry("short", close)
        if long_profit:
            self._submit_exit("long", "PROFIT_EXIT")
        if short_profit:
            self._submit_exit("short", "PROFIT_EXIT")
        for leg_name in ("long", "short"):
            if leg_name in self._stop_latched:
                self._submit_exit(leg_name, "STOP_EXIT")

    def _sync_legs_from_cache(self) -> None:
        """Rebuild legs lost on restart from the cached open positions of this strategy.

        ``entry_price`` is the position's ``avg_px_open``, so the source stop uses the same
        maths as at entry. A position without a usable average price, or a second position
        on an already tracked side, is adopted and stop-latched (reduce-only close, no entry).
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            leg_name = "long" if position.is_long else "short"
            if leg_name in self._pending_legs:
                continue
            leg = self._leg(leg_name)
            if leg.is_open and leg.position_id == position.id:
                continue
            if leg.is_open:
                # Another untracked position on this side: close the tracked one first.
                self._stop_latched.add(leg_name)
                continue
            avg = float(position.avg_px_open)
            leg.quantity = float(position.quantity)
            leg.entry_price = avg if avg > 0.0 else None
            leg.position_id = position.id
            if avg <= 0.0:
                self._stop_latched.add(leg_name)
                self._submit_exit(leg_name, "STOP_EXIT")

    def _leg(self, leg_name: str) -> _Leg:
        return self.long_leg if leg_name == "long" else self.short_leg

    def _leg_busy(self, leg_name: str) -> bool:
        return (
            self._leg(leg_name).is_open
            or leg_name in self._pending_legs
            or leg_name in self._stop_latched
        )

    def _release_stop_latches(self) -> None:
        """Keep a stopped leg latched until it is flat with no pending order."""
        for leg_name in tuple(self._stop_latched):
            if not self._leg(leg_name).is_open and leg_name not in self._pending_legs:
                self._stop_latched.discard(leg_name)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update(close)
        self.slow_ema.update(close)
        self.rsi.update(close)
        self.bar_position += 1

    def _submit_entry(self, leg_name: str, price: float) -> None:
        """Open one hedged leg through the managed sizing decision."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if leg_name == "long" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tags=[f"{leg_name.upper()}_ENTRY"],
        )
        self._pending_actions[order.client_order_id] = (leg_name, "entry")
        self._pending_legs.add(leg_name)
        self.submit_order(order)

    def _submit_exit(self, leg_name: str, tag: str) -> None:
        if leg_name in self._pending_legs:
            return
        leg = self.long_leg if leg_name == "long" else self.short_leg
        if not leg.is_open or leg.position_id is None:
            return
        assert self.instrument is not None
        side = OrderSide.SELL if leg_name == "long" else OrderSide.BUY
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=self.instrument.make_qty(leg.quantity),
            reduce_only=True,
            tags=[tag],
        )
        self._pending_actions[order.client_order_id] = (leg_name, "exit")
        self._pending_legs.add(leg_name)
        self.submit_order(order, position_id=leg.position_id)

    def _quantity(self, price: float):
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

    def on_order_filled(self, event) -> None:
        """Update the corresponding hedged leg after an entry or exit fill."""
        action = self._pending_actions.pop(event.client_order_id, None)
        if action is None:
            return
        leg_name, operation = action
        self._pending_legs.discard(leg_name)
        leg = self.long_leg if leg_name == "long" else self.short_leg
        fill_quantity = event.last_qty.as_double()
        if operation == "entry":
            old_notional = (leg.entry_price or 0.0) * leg.quantity
            leg.quantity += fill_quantity
            leg.entry_price = (old_notional + event.last_px.as_double() * fill_quantity) / leg.quantity
            leg.position_id = event.position_id
            return
        leg.quantity = max(0.0, leg.quantity - fill_quantity)
        if leg.quantity == 0.0:
            leg.reset()

    def _clear_pending(self, client_order_id: object) -> None:
        action = self._pending_actions.pop(client_order_id, None)
        if action is not None:
            self._pending_legs.discard(action[0])

    def on_order_rejected(self, event) -> None:
        self._clear_pending(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        self._clear_pending(event.client_order_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.rsi.reset()
        self.bar_position = 0
        self.long_leg.reset()
        self.short_leg.reset()
        self._pending_actions.clear()
        self._pending_legs.clear()
        self._stop_latched.clear()
