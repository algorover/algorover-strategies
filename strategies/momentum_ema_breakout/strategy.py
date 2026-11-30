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

STRATEGY_SLUG = "momentum-ema-breakout"


class _PineEma:
    """Calculate a Pine-compatible EMA seeded with a simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class MomentumEmaBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_period: PositiveInt = 5
    momentum_threshold: PositiveFloat = 50.0
    confirmation_bars: PositiveInt = 3
    ema_period: PositiveInt = 5
    profit_ticks: PositiveInt = 1000
    trail_ticks: PositiveInt = 60
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MomentumEmaBreakout(Strategy):
    """Trade consecutive momentum readings on the correct side of an EMA.

    FMZ 426794 evaluates three consecutive five-bar momentum readings against
    50. It enters long above EMA(5), enters short below EMA(5), and attaches a
    1000-tick profit target and a 60-tick trailing stop. Repeated same-side
    entries retain the existing net position; an opposite signal reverses it.
    Source bars are 30-MINUTE-LAST-EXTERNAL.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy balance notional_fraction
    maps to ``leverage x order_fraction`` of ``initial_capital``). A reversal closes the
    old side reduce-only first and opens the new side only from ``on_position_closed``
    once flat with no pending orders. The source trailing stop starts at the actual
    average fill (``avg_px_open``) and is the loss exit; it and the profit target cancel
    open orders and close reduce-only, latching until actually flat with nothing
    pending. After a restart the levels are rebuilt from ``avg_px_open``; a net
    position without a strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart-safe trailing stop and exit latch.
    """

    def __init__(self, config: MomentumEmaBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        history_size = int(config.momentum_period) + int(config.confirmation_bars)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=history_size)
        self._ema = _PineEma(int(config.ema_period))
        self._entry_price: float | None = None
        self._trail_extreme: float | None = None
        self._tracked_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        signals = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = False
        if in_position:
            # Without a strategy position record the levels cannot be rebuilt: exit.
            tracked = self._sync_position_tracking(is_long=is_long, is_short=is_short)
            exit_hit = not tracked or self._exit_touched(bar, is_long=is_long, is_short=is_short)
        else:
            self._reset_position_tracking()
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        long_signal, short_signal = signals
        close = bar.close.as_double()
        if long_signal and not is_long:
            self._open_or_defer(OrderSide.BUY, close, reverse=is_short)
        elif short_signal and not is_short:
            self._open_or_defer(OrderSide.SELL, close, reverse=is_long)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        """Update indicators and return ``(long_signal, short_signal)``."""
        close = bar.close.as_double()
        self._closes.append(close)
        self._ema.update(close)
        period = int(self.config.momentum_period)
        confirmations = int(self.config.confirmation_bars)
        if len(self._closes) < period + confirmations or self._ema.value is None:
            return None

        closes = list(self._closes)
        momentums = [
            closes[-1 - offset] - closes[-1 - offset - period]
            for offset in range(confirmations)
        ]
        threshold = float(self.config.momentum_threshold)
        long_signal = all(value > threshold for value in momentums) and close > self._ema.value
        short_signal = all(value < threshold for value in momentums) and close < self._ema.value
        return long_signal, short_signal

    def _sync_position_tracking(self, *, is_long: bool, is_short: bool) -> bool:
        """Track the held side from ``avg_px_open``; False when no strategy record exists."""
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if side == self._tracked_side and self._entry_price is not None:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._tracked_side = side
        self._entry_price = entry
        self._trail_extreme = entry
        return True

    def _exit_touched(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._entry_price is None or self._trail_extreme is None or self.instrument is None:
            return False
        tick_size = self.instrument.price_increment.as_double()
        profit_distance = int(self.config.profit_ticks) * tick_size
        trail_distance = int(self.config.trail_ticks) * tick_size
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long:
            self._trail_extreme = max(self._trail_extreme, high)
            profit_price = self._entry_price + profit_distance
            trail_price = self._trail_extreme - trail_distance
            return high >= profit_price or low <= trail_price
        if is_short:
            self._trail_extreme = min(self._trail_extreme, low)
            profit_price = self._entry_price - profit_distance
            trail_price = self._trail_extreme + trail_distance
            return low <= profit_price or high >= trail_price
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_or_defer(self, side: OrderSide, price: float, *, reverse: bool) -> None:
        if reverse:
            # Close first; the new side opens only once flat (on_position_closed).
            self._reset_position_tracking()
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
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

    def _reset_position_tracking(self) -> None:
        self._entry_price = None
        self._trail_extreme = None
        self._tracked_side = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema.reset()
        self._reset_position_tracking()
        self._exit_pending = False
        self._deferred_entry = None
