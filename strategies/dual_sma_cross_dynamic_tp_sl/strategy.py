from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-sma-cross-dynamic-tp-sl"


class DualSmaCrossDynamicTpSlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_length: PositiveInt = 50
    long_sma_length: PositiveInt = 100
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualSmaCrossDynamicTpSl(Strategy):
    """Trade dual-SMA crosses with close-based percentage exits.

    FMZ strategy 454728 runs on one-hour bars. A short SMA crossing above the
    long SMA enters or reverses long, while a cross below enters or reverses
    short. Exit levels are frozen from the signal-bar close and evaluated only
    against later bar closes, matching the executable Pine source.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite cross closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. A take-profit/stop-loss exit latches (cancel open orders, keep
    closing reduce-only) until flat with nothing pending; after a restart without frozen
    levels, they are rebuilt from the actual average entry price.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip and
    exit latch.
    """

    def __init__(self, config: DualSmaCrossDynamicTpSlConfig) -> None:
        super().__init__(config)
        if config.short_sma_length >= config.long_sma_length:
            raise ValueError("short_sma_length must be less than long_sma_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_sma = SimpleMovingAverage(int(config.short_sma_length))
        self._long_sma = SimpleMovingAverage(int(config.long_sma_length))
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._take_profit_level: float | None = None
        self._stop_loss_level: float | None = None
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
            self._advance_indicators(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        cross_up, cross_down = self._advance_indicators(close, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending_orders():
            return

        if cross_up:
            self._set_exit_levels(close, is_long=True)
            self._reverse_or_enter(OrderSide.BUY, close, is_long=is_long, is_short=is_short)
            return
        if cross_down:
            self._set_exit_levels(close, is_long=False)
            self._reverse_or_enter(OrderSide.SELL, close, is_long=is_long, is_short=is_short)
            return

        if not in_position:
            return
        if self._take_profit_level is None or self._stop_loss_level is None:
            entry = self._average_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold.
                self._latch_exit(True)
                return
            self._set_exit_levels(entry, is_long=is_long)
        if self.exit_reached(
            close,
            is_long=is_long,
            is_short=is_short,
            take_profit_level=self._take_profit_level,
            stop_loss_level=self._stop_loss_level,
        ):
            self._latch_exit(True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _advance_indicators(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        previous_short = self._previous_short
        previous_long = self._previous_long
        self._short_sma.update_raw(close)
        self._long_sma.update_raw(close)

        cross_up = cross_down = False
        if (
            trade
            and self._short_sma.initialized
            and self._long_sma.initialized
            and previous_short is not None
            and previous_long is not None
        ):
            current_short = float(self._short_sma.value)
            current_long = float(self._long_sma.value)
            cross_up, cross_down = self.cross_signals(
                previous_short,
                previous_long,
                current_short,
                current_long,
            )

        if self._short_sma.initialized and self._long_sma.initialized:
            self._previous_short = float(self._short_sma.value)
            self._previous_long = float(self._long_sma.value)
        return cross_up, cross_down

    @staticmethod
    def cross_signals(
        previous_short: float,
        previous_long: float,
        current_short: float,
        current_long: float,
    ) -> tuple[bool, bool]:
        """Return ``(cross_up, cross_down)`` using Pine crossover semantics."""
        cross_up = previous_short <= previous_long and current_short > current_long
        cross_down = previous_short >= previous_long and current_short < current_long
        return cross_up, cross_down

    def _set_exit_levels(self, entry_price: float, *, is_long: bool) -> None:
        take_profit_ratio = float(self.config.take_profit_pct) / 100.0
        stop_loss_ratio = float(self.config.stop_loss_pct) / 100.0
        direction = 1.0 if is_long else -1.0
        self._take_profit_level = entry_price * (1.0 + direction * take_profit_ratio)
        self._stop_loss_level = entry_price * (1.0 - direction * stop_loss_ratio)

    @staticmethod
    def exit_reached(
        close: float,
        *,
        is_long: bool,
        is_short: bool,
        take_profit_level: float | None,
        stop_loss_level: float | None,
    ) -> bool:
        """Return whether a later bar close reaches either frozen exit level."""
        if take_profit_level is None or stop_loss_level is None:
            return False
        if is_long:
            return close >= take_profit_level or close <= stop_loss_level
        if is_short:
            return close <= take_profit_level or close >= stop_loss_level
        return False

    def _reverse_or_enter(
        self, side: OrderSide, price: float, *, is_long: bool, is_short: bool,
    ) -> None:
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_sma.reset()
        self._long_sma.reset()
        self._previous_short = None
        self._previous_long = None
        self._take_profit_level = None
        self._stop_loss_level = None
        self._exit_pending = False
        self._deferred_entry = None
