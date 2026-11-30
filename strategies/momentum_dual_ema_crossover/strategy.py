from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_crossover_signal(
    previous_short: float,
    previous_long: float,
    current_short: float,
    current_long: float,
) -> int:
    """Return 1 for a bullish cross, -1 for a bearish cross, or 0."""
    if previous_short <= previous_long and current_short > current_long:
        return 1
    if previous_short >= previous_long and current_short < current_long:
        return -1
    return 0


def bracket_prices(
    entry_price: float,
    side: int,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Return the stop and take-profit prices for a signed position side."""
    stop_fraction = stop_loss_pct / 100.0
    profit_fraction = take_profit_pct / 100.0
    if side > 0:
        return entry_price * (1.0 - stop_fraction), entry_price * (1.0 + profit_fraction)
    return entry_price * (1.0 + stop_fraction), entry_price * (1.0 - profit_fraction)


def bracket_exit_reason(
    side: int,
    high: float,
    low: float,
    stop_price: float,
    take_profit_price: float,
) -> str | None:
    """Return the triggered bracket leg, with stop precedence on ambiguous bars."""
    if side > 0:
        if low <= stop_price:
            return "stop"
        if high >= take_profit_price:
            return "take_profit"
    else:
        if high >= stop_price:
            return "stop"
        if low <= take_profit_price:
            return "take_profit"
    return None


STRATEGY_SLUG = "momentum-dual-ema-crossover"


class MomentumDualEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 8
    long_ema_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 16.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.22322


class MomentumDualEmaCrossover(Strategy):
    """Trade confirmed 8/21 EMA crosses with fixed stop and profit brackets.

    The source evaluates one-day bars at their close and reverses on an
    opposite crossover. Its default Pine sizing is one fixed unit. Bracket
    levels are fixed from the signal-bar close for the lifetime of each entry.

    Strategy Refactor V3: the source fixed one-unit quantity is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (``order_fraction`` maps one ETH at the benchmark-window median daily close).
    A reversal closes reduce-only first and opens the opposite side only once
    ``on_position_closed`` proves the account flat with nothing pending (same bar
    only). A bracket touch cancels open orders and closes reduce-only through a
    latch until flat with nothing pending. A position without bracket state (for
    example after a restart) rebuilds the bracket from the actual average entry
    price, or is closed when no strategy position record exists.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, bracket rebuild and exit latch; ``order_quantity`` removed.
    """

    def __init__(self, config: MomentumDualEmaCrossoverConfig) -> None:
        super().__init__(config)
        if config.short_ema_period >= config.long_ema_period:
            raise ValueError("short_ema_period must be less than long_ema_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_period))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_period))
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._bracket_side = 0
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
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
            self._advance_emas(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance_emas(bar.close.as_double())
        self._trade(bar, signal)

    def _trade(self, bar: Bar, signal: int) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending or (
            in_position and self._bracket_touched(bar, side=1 if is_long else -1)
        )
        if exit_now:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending():
            return

        close = bar.close.as_double()
        if signal > 0 and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signal < 0 and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the current net position; the opposite entry waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance_emas(self, close: float) -> int:
        self._short_ema.update_raw(close)
        self._long_ema.update_raw(close)
        if not (self._short_ema.initialized and self._long_ema.initialized):
            return 0

        current_short = float(self._short_ema.value)
        current_long = float(self._long_ema.value)
        signal = 0
        if self._previous_short is not None and self._previous_long is not None:
            signal = ema_crossover_signal(
                self._previous_short,
                self._previous_long,
                current_short,
                current_long,
            )
        self._previous_short = current_short
        self._previous_long = current_long
        return signal

    def _bracket_touched(self, bar: Bar, *, side: int) -> bool:
        """Return True when the bracket is hit or cannot be rebuilt for the open position."""
        if self._bracket_side != side or self._stop_price is None or self._take_profit_price is None:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                # No strategy position record (e.g. after a restart): exit, never hold unprotected.
                return True
            self._bracket_side = side
            self._stop_price, self._take_profit_price = bracket_prices(
                entry,
                side,
                float(self.config.stop_loss_pct),
                float(self.config.take_profit_pct),
            )
        reason = bracket_exit_reason(
            self._bracket_side,
            bar.high.as_double(),
            bar.low.as_double(),
            self._stop_price,
            self._take_profit_price,
        )
        return reason is not None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, order_side: OrderSide, entry_price: float) -> None:
        quantity = self._quantity(entry_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )
        side = 1 if order_side == OrderSide.BUY else -1
        self._bracket_side = side
        self._stop_price, self._take_profit_price = bracket_prices(
            entry_price,
            side,
            float(self.config.stop_loss_pct),
            float(self.config.take_profit_pct),
        )

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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

    def _clear_bracket(self) -> None:
        self._bracket_side = 0
        self._stop_price = None
        self._take_profit_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._previous_short = None
        self._previous_long = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
