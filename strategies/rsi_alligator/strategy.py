from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-alligator"


def signal_direction(
    previous_jaw: float,
    previous_teeth: float,
    previous_lips: float,
    jaw: float,
    teeth: float,
    lips: float,
) -> str | None:
    """Return ``long``, ``short``, or ``None`` for one completed source bar."""
    lips_crossed_above = previous_lips <= previous_jaw and lips > jaw
    teeth_crossed_above = previous_teeth <= previous_jaw and teeth > jaw
    if (lips_crossed_above and teeth > jaw) or (teeth_crossed_above and lips > jaw):
        return "long"

    lips_crossed_below = previous_lips >= previous_jaw and lips < jaw
    teeth_crossed_below = previous_teeth >= previous_jaw and teeth < jaw
    if (lips_crossed_below and teeth < jaw) or (teeth_crossed_below and lips < jaw):
        return "short"
    return None


def long_exit_reason(
    open_price: float,
    high_price: float,
    low_price: float,
    entry_price: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> str | None:
    """Return the first emulated Pine exit touched inside a completed bar.

    Pine's historical broker emulator assumes an open-high-low-close path when
    the open is closer to the high, otherwise an open-low-high-close path.
    """
    stop_price = entry_price * (1.0 - stop_loss_pct / 100.0)
    take_price = entry_price * (1.0 + take_profit_pct / 100.0)
    stop_touched = low_price <= stop_price
    take_touched = high_price >= take_price
    if stop_touched and take_touched:
        return "take_profit" if high_price - open_price < open_price - low_price else "stop_loss"
    if stop_touched:
        return "stop_loss"
    if take_touched:
        return "take_profit"
    return None


class RsiAlligatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    jaw_period: PositiveInt = 34
    teeth_period: PositiveInt = 5
    lips_period: PositiveInt = 13
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 90.0
    warmup_days: PositiveInt = 40
    short_stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiAlligator(Strategy):
    """Daily RSI alligator crossover strategy migrated from FMZ 434562.

    Confirmed dual-RSI crosses reverse the net position. The source attaches
    stop-loss and take-profit exits only to long positions.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``); the preset keeps the full 1.0 fraction at leverage 1 with a 1.0
    envelope. A reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending (the port closed and opened in the
    same bar). The source long stop/take-profit now use the cached position ``avg_px_open``
    (equal to the tracked fill for one entry fill, and available after a restart), and the
    added ``short_stop_loss_pct`` closes a short when a completed bar high breaches that
    distance above the actual average entry. A net position without a strategy position
    record is closed. Risk exits latch (cancel orders, reduce-only close) until flat with
    nothing pending; no entry on that path.
    """

    def __init__(self, config: RsiAlligatorConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.short_stop_loss_pct < 100:
            raise ValueError("short_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._jaw = RelativeStrengthIndex(
            int(config.jaw_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._teeth = RelativeStrengthIndex(
            int(config.teeth_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._lips = RelativeStrengthIndex(
            int(config.lips_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_values: tuple[float, float, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        direction = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction is None or self._has_pending():
            return
        close = bar.close.as_double()
        if direction == "long" and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif direction == "short" and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, trade: bool) -> str | None:
        close = bar.close.as_double()
        self._jaw.update_raw(close)
        self._teeth.update_raw(close)
        self._lips.update_raw(close)
        if not (self._jaw.initialized and self._teeth.initialized and self._lips.initialized):
            return None

        current_values = (
            float(self._jaw.value),
            float(self._teeth.value),
            float(self._lips.value),
        )
        previous_values = self._previous_values
        self._previous_values = current_values
        if not trade or previous_values is None or self.instrument is None:
            return None
        return signal_direction(*previous_values, *current_values)

    def _has_pending(self) -> bool:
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
            )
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

    def _risk_exit_hit(self, open_: float, high: float, low: float, *, is_long: bool) -> bool:
        """Source long stop/take-profit and the V3 short stop from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if is_long:
            return long_exit_reason(
                open_, high, low, entry,
                float(self.config.stop_loss_pct), float(self.config.take_profit_pct),
            ) is not None
        return high * 100.0 >= entry * (100.0 + float(self.config.short_stop_loss_pct))

    def _flip(self, side: OrderSide, price: float) -> None:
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

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._jaw.reset()
        self._teeth.reset()
        self._lips.reset()
        self._previous_values = None
