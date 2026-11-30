from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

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


PositionSide = Literal[-1, 0, 1]
STRATEGY_SLUG = "ssl-channel-green-volume-strategy"


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close


class SimpleMovingAverage:
    """Maintain a full-window simple moving average of closing prices."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._values: deque[float] = deque()
        self._sum = 0.0

    def update(self, close: float) -> None:
        self._values.append(close)
        self._sum += close
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        self.value = self._sum / self.period if len(self._values) == self.period else None


def signal_side(
    *,
    open_price: float,
    close: float,
    average: float,
    atr: float,
    multiplier: float,
) -> PositionSide:
    """Return the source entry direction, where both sides require a green bar."""
    if close <= open_price:
        return 0
    if close > average + multiplier * atr:
        return 1
    if close < average - multiplier * atr:
        return -1
    return 0


@dataclass(frozen=True)
class ExitLevels:
    """Price levels represented by Pine's tick-distance loss and profit arguments."""

    stop: float
    target: float


def exit_levels(
    *,
    side: PositionSide,
    entry_price: float,
    source_close: float,
    price_increment: float,
    target_percent: float,
    stop_loss_percent: float,
) -> ExitLevels:
    """Convert the source's price-like loss/profit values into tick distances."""
    if side not in (-1, 1):
        raise ValueError("side must be long or short")
    if entry_price <= 0.0 or source_close <= 0.0 or price_increment <= 0.0:
        raise ValueError("prices and price increment must be positive")
    if side == 1:
        stop_distance = source_close * (1.0 - stop_loss_percent / 100.0) * price_increment
        target_distance = source_close * (1.0 + target_percent / 100.0) * price_increment
        return ExitLevels(entry_price - stop_distance, entry_price + target_distance)
    stop_distance = source_close * (1.0 + stop_loss_percent / 100.0) * price_increment
    target_distance = source_close * (1.0 - target_percent / 100.0) * price_increment
    return ExitLevels(entry_price + stop_distance, entry_price - target_distance)


def exit_triggered(*, side: PositionSide, high: float, low: float, levels: ExitLevels) -> bool:
    """Return whether a completed bar crossed either active protective level."""
    if side == 1:
        return low <= levels.stop or high >= levels.target
    if side == -1:
        return high >= levels.stop or low <= levels.target
    return False


class SslChannelGreenVolumeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric defaults from FMZ 443990."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    multiplier: PositiveFloat = 1.5
    target_percent: PositiveFloat = 1.0
    stop_loss_percent: PositiveFloat = 0.5
    warmup_days: PositiveInt = 14
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.002232


class SslChannelGreenVolumeStrategy(Strategy):
    """Trade daily SSL channel breakouts with source-compatible tick-distance exits.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot. The source fixed 1-unit
    ``trade_size`` maps to ``order_fraction`` 0.00186 at venue leverage 10 (1 ETH at the
    1860.175 USDT median daily close of 2026-05-22..2026-08-20). The source reversed with
    one netting order of trade_size plus the open quantity; a signal against an open
    position now closes it reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. The source tick-distance
    stop/target stays anchored at the entry signal close; after a restart it is anchored at
    the actual average entry, and a net position without a strategy position record is
    closed. Protective exits latch (cancel orders, reduce-only close) until flat with
    nothing pending; no entry on that path. Shutdown cancels orders and closes reduce-only.
    """

    def __init__(self, config: SslChannelGreenVolumeConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.atr = WilderAtr(config.length)
        self.average = SimpleMovingAverage(config.length)
        self._entry_price: float | None = None
        self._exit_levels: ExitLevels | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[PositionSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update(high, low, close)
        self.average.update(close)
        if not allow_orders or self.atr.value is None or self.average.value is None:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        current = self._current_side()
        exit_hit = False
        if current == 0:
            self._entry_price = None
            self._exit_levels = None
        elif self._entry_price is None and not self._restore_entry():
            # Net position without a strategy position record: exit rather than hold unprotected.
            exit_hit = True
        elif self._exit_levels is not None and exit_triggered(
            side=current,
            high=high,
            low=low,
            levels=self._exit_levels,
        ):
            exit_hit = True
        if self._exit_pending or exit_hit:
            self._entry_price = None
            self._exit_levels = None
            if self._latch_exit(current != 0):
                return
            current = 0
        if self._has_pending():
            return

        desired = signal_side(
            open_price=open_price,
            close=close,
            average=self.average.value,
            atr=self.atr.value,
            multiplier=float(self.config.multiplier),
        )
        if desired != 0 and desired != current:
            if current != 0:
                self._flip(desired, close)
            else:
                self._enter(desired, close)
            return

        if current != 0:
            assert self._entry_price is not None
            self._exit_levels = self._levels(current, self._entry_price, close)

    def _levels(self, side: PositionSide, entry_price: float, source_close: float) -> ExitLevels:
        assert self.instrument is not None
        return exit_levels(
            side=side,
            entry_price=entry_price,
            source_close=source_close,
            price_increment=self.instrument.price_increment.as_double(),
            target_percent=float(self.config.target_percent),
            stop_loss_percent=float(self.config.stop_loss_percent),
        )

    def _restore_entry(self) -> bool:
        """Anchor the protective levels at the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        return True

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _enter(self, side: PositionSide, price: float) -> None:
        """Submit one managed-size opening order; levels anchor at the signal close."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
                quantity=quantity,
            )
        )
        self._entry_price = price
        self._exit_levels = self._levels(side, price, price)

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

    def _flip(self, side: PositionSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
