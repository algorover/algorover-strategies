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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Price
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-donchian-channel-breakout"


@dataclass(frozen=True)
class _Signal:
    """Signal decisions calculated from one completed bar."""

    enter_long: bool = False
    enter_short: bool = False
    exit_long: bool = False
    exit_short: bool = False


class _DualDonchianSignals:
    """Calculate Pine-compatible channels using only earlier completed bars."""

    def __init__(self, slow_length: int, fast_length: int, volatility_pct: float) -> None:
        self._slow_length = slow_length
        self._fast_length = fast_length
        self._volatility_pct = volatility_pct
        self._highs: deque[float] = deque(maxlen=slow_length)
        self._lows: deque[float] = deque(maxlen=slow_length)
        self._previous_close: float | None = None
        self._previous_slow_upper: float | None = None
        self._previous_slow_lower: float | None = None
        self._previous_fast_upper: float | None = None
        self._previous_fast_lower: float | None = None

    def update(self, high: float, low: float, close: float) -> _Signal:
        """Return decisions for the current bar, then add it to future channels."""
        signal = _Signal()
        if len(self._highs) == self._slow_length:
            highs = list(self._highs)
            lows = list(self._lows)
            slow_upper = max(highs)
            slow_lower = min(lows)
            fast_upper = max(highs[-self._fast_length :])
            fast_lower = min(lows[-self._fast_length :])
            previous_close = self._previous_close
            if (
                previous_close is not None
                and self._previous_slow_upper is not None
                and self._previous_slow_lower is not None
                and self._previous_fast_upper is not None
                and self._previous_fast_lower is not None
            ):
                width_pct = (slow_upper - slow_lower) / slow_lower * 100.0
                signal = _Signal(
                    enter_long=(
                        previous_close <= self._previous_slow_upper
                        and close > slow_upper
                        and width_pct > self._volatility_pct
                    ),
                    enter_short=(
                        previous_close >= self._previous_slow_lower
                        and close < slow_lower
                        and width_pct > self._volatility_pct
                    ),
                    exit_long=(
                        previous_close >= self._previous_fast_lower and close < fast_lower
                    ),
                    exit_short=(
                        previous_close <= self._previous_fast_upper and close > fast_upper
                    ),
                )
            self._previous_slow_upper = slow_upper
            self._previous_slow_lower = slow_lower
            self._previous_fast_upper = fast_upper
            self._previous_fast_lower = fast_lower
        self._highs.append(high)
        self._lows.append(low)
        self._previous_close = close
        return signal


class DualDonchianChannelBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_length: int = 50
    fast_length: int = 30
    volatility_pct: float = 3.0
    enable_long: bool = True
    long_take_profit_pct: float = 2.0
    enable_short: bool = True
    short_take_profit_pct: float = 2.0
    take_profit_fraction_pct: float = 50.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: int = 3
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualDonchianChannelBreakout(Strategy):
    """Trade prior-bar Donchian breakouts and fast-channel reversals.

    This is a native port of FMZ strategy 442343. Entries use close crossings of
    the prior slow channel after its width exceeds the configured percentage.
    Existing positions close on an opposite crossing of the prior fast channel.
    Each newly opened position receives one reduce-only limit order for the
    configured fraction at its side-specific profit percentage.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. An opposite breakout cancels open orders
    and closes reduce-only first; the new entry is deferred to
    ``on_position_closed`` and opens only once flat with no pending orders (the
    source submitted one netting order sized target plus the old position). The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches that percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualDonchianChannelBreakoutConfig) -> None:
        super().__init__(config)
        if int(config.slow_length) < 2:
            raise ValueError("slow_length must be at least 2")
        if int(config.fast_length) < 1 or int(config.fast_length) > int(config.slow_length):
            raise ValueError("fast_length must be between 1 and slow_length")
        if float(config.volatility_pct) < 0.0:
            raise ValueError("volatility_pct must be non-negative")
        if float(config.long_take_profit_pct) < 0.0 or float(config.short_take_profit_pct) < 0.0:
            raise ValueError("take-profit percentages must be non-negative")
        if not 0.0 < float(config.take_profit_fraction_pct) <= 100.0:
            raise ValueError("take_profit_fraction_pct must be in (0, 100]")
        if int(config.warmup_days) < 1:
            raise ValueError("warmup_days must be positive")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._signals = self._new_signals()
        self._take_profit_armed = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signals(self) -> _DualDonchianSignals:
        return _DualDonchianSignals(
            int(self.config.slow_length),
            int(self.config.fast_length),
            float(self.config.volatility_pct),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signal = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signal is None:
            return
        position = self._position()
        is_long = bool(position and position.is_long)
        is_short = bool(position and position.is_short)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), position,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signal.enter_long and self.config.enable_long and not is_long:
            self._reverse_or_enter(OrderSide.BUY, bar.close.as_double(), in_position)
            return
        if signal.enter_short and self.config.enable_short and not is_short:
            self._reverse_or_enter(OrderSide.SELL, bar.close.as_double(), in_position)
            return
        if (is_long and signal.exit_long) or (is_short and signal.exit_short):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_armed = False

    def _reverse_or_enter(self, side: OrderSide, price: float, in_position: bool) -> None:
        if self._has_non_exit_orders():
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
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

    def _stop_hit(self, high: float, low: float, position) -> bool:
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if position.is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _advance(self, bar: Bar, *, trade: bool) -> _Signal | None:
        signal = self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        return signal if trade else None

    def _position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._target_quantity(price)
        if quantity is None:
            return
        self._take_profit_armed = False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _target_quantity(self, price: float):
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

    def on_position_opened(self, event) -> None:
        """Place the source strategy's single partial take-profit limit order."""
        if self.instrument is None or self._take_profit_armed:
            return
        position = self._position()
        if position is None:
            return
        fraction = float(self.config.take_profit_fraction_pct) / 100.0
        try:
            quantity = self.instrument.make_qty(
                position.quantity.as_double() * fraction,
                round_down=True,
            )
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        if position.is_long:
            side = OrderSide.SELL
            profit_pct = float(self.config.long_take_profit_pct)
            target = float(position.avg_px_open) * (1.0 + profit_pct / 100.0)
        else:
            side = OrderSide.BUY
            profit_pct = float(self.config.short_take_profit_pct)
            target = float(position.avg_px_open) * (1.0 - profit_pct / 100.0)
        price = self.instrument.make_price(target)
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=price,
                reduce_only=True,
            ),
        )
        self._take_profit_armed = True

    def _has_non_exit_orders(self) -> bool:
        return bool(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def on_position_closed(self, event) -> None:
        self._take_profit_armed = False
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals = self._new_signals()
        self._take_profit_armed = False
        self._exit_pending = False
        self._deferred_entry = None
