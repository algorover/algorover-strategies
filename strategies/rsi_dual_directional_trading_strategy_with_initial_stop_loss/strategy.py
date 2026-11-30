from __future__ import annotations

from datetime import timedelta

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


class WilderAverage:
    """Track Pine RMA seeding and recursive updates."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineRsi:
    """Calculate Pine-compatible RSI from completed close prices."""

    def __init__(self, length: int) -> None:
        self.previous_close: float | None = None
        self.average_gain = WilderAverage(length)
        self.average_loss = WilderAverage(length)

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        gain = self.average_gain.update(max(change, 0.0))
        loss = self.average_loss.update(max(-change, 0.0))
        if gain is None or loss is None:
            return None
        if loss == 0.0:
            return 100.0
        if gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + gain / loss)


def classify_rsi_cross(previous: float, current: float) -> str | None:
    """Return the FMZ position action for one completed RSI transition."""
    if previous < 60.0 <= current:
        return "ENTER_LONG"
    if previous > 40.0 >= current:
        return "ENTER_SHORT"
    if previous > 60.0 >= current:
        return "EXIT_LONG"
    if previous < 40.0 <= current:
        return "EXIT_SHORT"
    return None


class RsiCrossSignal:
    """Emit the FMZ RSI action from successive completed hourly bars."""

    def __init__(self, length: int) -> None:
        self.rsi = PineRsi(length)
        self.previous_rsi: float | None = None

    def update(self, close: float) -> str | None:
        current_rsi = self.rsi.update(close)
        if current_rsi is None:
            return None
        action = None
        if self.previous_rsi is not None:
            action = classify_rsi_cross(self.previous_rsi, current_rsi)
        self.previous_rsi = current_rsi
        return action


def stop_prices(close: float, percentage: float) -> tuple[float, float]:
    """Return `(long_stop, short_stop)` using the source bar close."""
    fraction = percentage / 100.0
    return close * (1.0 - fraction), close * (1.0 + fraction)


STRATEGY_SLUG = "rsi-dual-directional-trading-strategy-with-initial-stop-loss"


class RsiDualDirectionalTradingStrategyWithInitialStopLossConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """FMZ 445784 hourly RSI crossing and stop configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    initial_stop_loss_percentage: PositiveFloat = 6.0
    stop_loss_pct: PositiveFloat = 6.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00076


class RsiDualDirectionalTradingStrategyWithInitialStopLoss(Strategy):
    """Trade FMZ 445784 RSI crossings in both directions with close-based stops.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the source's fixed one-unit quantity maps to
    ``order_fraction``). A reversal closes the open position reduce-only first and defers
    the new entry until ``on_position_closed`` proves the account flat with no pending
    orders, instead of one double-size netting order; a same-side entry signal while
    already positioned does not add (Pine ``strategy.entry`` without pyramiding). The
    source stop levels are re-anchored to every completed close, so the added
    ``stop_loss_pct`` loss exit measures from the actual average entry price. Both stops
    close reduce-only through a persistent latch (cancel open orders, keep closing) until
    flat with nothing pending; a net position without a strategy position record is
    closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RsiDualDirectionalTradingStrategyWithInitialStopLossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.initial_stop_loss_percentage < 100:
            raise ValueError("initial_stop_loss_percentage must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal = RsiCrossSignal(config.rsi_length)
        self.long_stop: float | None = None
        self.short_stop: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        action = self.signal.update(close)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        loss_hit = in_position and self._loss_stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or loss_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending_orders():
            return

        stop_hit = (is_long and self.long_stop is not None and bar.low.as_double() <= self.long_stop) or (
            is_short and self.short_stop is not None and bar.high.as_double() >= self.short_stop
        )
        if stop_hit:
            self._latch_exit(True)
            return

        if action == "ENTER_LONG" and not is_long:
            self._open_or_reverse(OrderSide.BUY, close, reversing=is_short)
        elif action == "EXIT_LONG" and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif action == "ENTER_SHORT" and not is_short:
            self._open_or_reverse(OrderSide.SELL, close, reversing=is_long)
        elif action == "EXIT_SHORT" and is_short:
            self.close_all_positions(trade_id, reduce_only=True)

        # Pine recalculates both strategy.exit stop values from every completed close.
        self.long_stop, self.short_stop = stop_prices(close, self.config.initial_stop_loss_percentage)

    def _open_or_reverse(self, side: OrderSide, price: float, *, reversing: bool) -> None:
        if reversing:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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
        self.long_stop = None
        self.short_stop = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _loss_stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit one managed-size market entry."""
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

    def on_reset(self) -> None:
        self.signal = RsiCrossSignal(self.config.rsi_length)
        self.long_stop = None
        self.short_stop = None
        self._exit_pending = False
        self._deferred_entry = None
