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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "volume-based-dynamic-dca-strategy"


def dca_leg_units(num_orders: int) -> int:
    """Total source leg multipliers: 1 + 1 + 2 + ... + (num_orders - 1)."""
    return 1 + (num_orders - 1) * num_orders // 2


class VolumeBasedDynamicDcaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    swing_points: PositiveInt = 3
    median_drop_multiplier: PositiveFloat = 1.1
    floating_loss_pct: float = -5.0
    num_orders: PositiveInt = 5
    relative_volume_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 2.0
    take_profit_multiplier: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0625
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.83


class _SignalState:
    """Maintain confirmed pivots, drop history, and relative-volume state."""

    def __init__(self, swing_points: int, volume_length: int) -> None:
        self.swing_points = swing_points
        self._lows: deque[float] = deque(maxlen=2 * swing_points + 1)
        self._volumes: deque[float] = deque(maxlen=volume_length)
        self._pivot_value: float | None = None
        self._drops: deque[float] = deque(maxlen=4000)
        self.base_is_active = False

    @property
    def average_drop_pct(self) -> float | None:
        if not self._drops:
            return None
        return sum(self._drops) / len(self._drops)

    def advance(self, low: float, close: float, volume: float) -> dict[str, float | bool | None]:
        """Advance one bar and return the current signal inputs.

        The returned mapping contains ``pivot_confirmed``, ``pivot_price``,
        ``relative_volume``, and ``average_drop_pct``.
        """

        self._lows.append(low)
        self._volumes.append(volume)
        pivot_confirmed = False
        window_size = 2 * self.swing_points + 1
        if len(self._lows) == window_size:
            values = list(self._lows)
            candidate = values[self.swing_points]
            neighbors = values[: self.swing_points] + values[self.swing_points + 1 :]
            if candidate < min(neighbors):
                previous = self._pivot_value
                self._pivot_value = candidate
                self.base_is_active = True
                pivot_confirmed = True
                if previous is not None and candidate < previous:
                    self._drops.append((previous - candidate) / previous * 100.0)

        relative_volume = None
        if len(self._volumes) == self._volumes.maxlen:
            average_volume = sum(self._volumes) / len(self._volumes)
            if average_volume > 0.0:
                relative_volume = volume / average_volume

        average_drop = self.average_drop_pct
        return {
            "pivot_confirmed": pivot_confirmed,
            "pivot_price": self._pivot_value,
            "relative_volume": relative_volume,
            "average_drop_pct": average_drop,
            "close": close,
        }


def _entry_signal(
    state: dict[str, float | bool | None],
    *,
    median_drop_multiplier: float,
    volume_multiplier: float,
    base_is_active: bool,
) -> bool:
    """Return whether the FMZ price and relative-volume conditions are met."""

    average_drop = state["average_drop_pct"]
    relative_volume = state["relative_volume"]
    pivot_price = state["pivot_price"]
    close = state["close"]
    if not all(isinstance(value, (int, float)) for value in (average_drop, relative_volume, pivot_price, close)):
        return False
    adjusted_buy_price = float(pivot_price) * (
        1.0 - float(average_drop) / 100.0 * median_drop_multiplier
    )
    return (
        base_is_active
        and float(close) <= adjusted_buy_price
        and float(relative_volume) > volume_multiplier
    )


class VolumeBasedDynamicDcaStrategy(Strategy):
    """Long-only volume breakout DCA port of FMZ strategy 448073.

    A confirmed pivot activates one entry opportunity. Declining pivots build an
    average drop percentage, and an entry requires price below the adjusted pivot
    plus elevated relative volume. Later pivots can activate one DCA leg when the
    open position has reached the configured floating loss. The position exits
    when close reaches the dynamic average-price profit target.

    Changelog 2026-09-26: Strategy Refactor V3. Leg ``n`` is one managed
    capital-fraction order of ``order_fraction x n`` (source leg numbers 1, 1, 2, ...,
    ``num_orders - 1``) of initial capital x leverage, replacing ``balance /
    2 ** (num_orders - 1) x n`` (preset 1/16 = 0.0625 at leverage 1), sized against
    the Runtime exposure snapshot; ``order_fraction x (1 + (n - 1) n / 2)`` must fit the
    envelope. Added a percent loss exit from the actual average fill
    (``stop_loss_pct``) on completed bars with a reduce-only exit latch.
    """

    def __init__(self, config: VolumeBasedDynamicDcaStrategyConfig) -> None:
        super().__init__(config)
        if config.floating_loss_pct >= 0.0:
            raise ValueError("floating_loss_pct must be negative")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        units = dca_leg_units(int(config.num_orders))
        if config.order_fraction * units > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x total DCA leg units exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            int(config.swing_points),
            int(config.relative_volume_length),
        )
        self._legs = 0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        stop_hit = in_position and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long and self._legs:
            self._legs = 0
        elif is_long and not self._legs:
            # Restart with an open position: it holds at least one leg.
            self._legs = 1

        average_drop = state["average_drop_pct"]
        if is_long and isinstance(average_drop, (int, float)):
            average_price = self._average_open_price()
            if average_price is not None:
                take_profit = average_price * (
                    1.0 + float(average_drop) / 100.0 * float(self.config.take_profit_multiplier)
                )
                if bar.close.as_double() >= take_profit:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._legs = 0
                    return

        signal = _entry_signal(
            state,
            median_drop_multiplier=float(self.config.median_drop_multiplier),
            volume_multiplier=float(self.config.volume_multiplier),
            base_is_active=self._signals.base_is_active,
        )
        if not signal:
            return
        close = bar.close.as_double()
        if not is_long:
            if self._submit_leg(close, order_number=1):
                self._signals.base_is_active = False
            return

        average_price = self._average_open_price()
        if average_price is None or self._legs >= int(self.config.num_orders):
            return
        floating_loss = (close - average_price) / average_price * 100.0
        if floating_loss <= float(self.config.floating_loss_pct):
            if self._submit_leg(close, order_number=max(self._legs, 1)):
                self._signals.base_is_active = False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool | None] | None:
        state = self._signals.advance(
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        return state if trade else None

    def _average_open_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_hit(self, low: float) -> bool:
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
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._legs = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _submit_leg(self, price: float, *, order_number: int) -> bool:
        quantity = self._qty(price, float(order_number))
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._legs += 1
        return True

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Size one DCA leg from the Runtime snapshot; never assume flat or read balance.

        ``size_multiplier`` is the source's bounded leg number (1..num_orders - 1).
        """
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
                strategy_size_multiplier=size_multiplier,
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
                "strategy_size_multiplier": size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = _SignalState(
            int(self.config.swing_points),
            int(self.config.relative_volume_length),
        )
        self._legs = 0
        self._exit_pending = False
