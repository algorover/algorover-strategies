from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def crossed_under(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""
    return previous_left >= previous_right and left < right


class _MovingAverageCrossoverSignal:
    """Calculate Pine-compatible WMA/SMA values and return directional crosses."""

    def __init__(self, wma_length: int, sma_length: int) -> None:
        self._wma_length = wma_length
        self._sma_length = sma_length
        self._closes: deque[float] = deque(maxlen=max(wma_length, sma_length))
        self._previous_wma: float | None = None
        self._previous_sma: float | None = None
        self.wma = 0.0
        self.sma = 0.0

    @property
    def initialized(self) -> bool:
        return self._previous_wma is not None and self._previous_sma is not None

    def update(self, close: float) -> tuple[bool, bool] | None:
        """Update both averages and return ``(cross_up, cross_down)`` once comparable."""
        self._closes.append(close)
        if len(self._closes) < max(self._wma_length, self._sma_length):
            return None

        values = list(self._closes)
        wma_values = values[-self._wma_length :]
        weight_sum = self._wma_length * (self._wma_length + 1) / 2.0
        self.wma = sum(
            value * weight for weight, value in enumerate(wma_values, start=1)
        ) / weight_sum
        self.sma = sum(values[-self._sma_length :]) / self._sma_length

        if self._previous_wma is None or self._previous_sma is None:
            self._previous_wma = self.wma
            self._previous_sma = self.sma
            return None

        cross_up = crossed_over(self._previous_wma, self._previous_sma, self.wma, self.sma)
        cross_down = crossed_under(self._previous_wma, self._previous_sma, self.wma, self.sma)
        self._previous_wma = self.wma
        self._previous_sma = self.sma
        return cross_up, cross_down


STRATEGY_SLUG = "interwoven-moving-average-crossover"


class InterwovenMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wma_length: PositiveInt = 9
    sma_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class InterwovenMovingAverageCrossover(Strategy):
    """Trade WMA/SMA crosses in both directions with fixed percentage exits.

    FMZ 442110 uses a 9-bar WMA and a 21-bar SMA on one-hour bars. A cross
    reverses the position when necessary. Stop-loss and take-profit levels are
    fixed from the signal-bar close, the bar-engine proxy for the market entry.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing balance x notional_fraction sizing). A cross
    against an open position closes it reduce-only first and defers the new entry until
    on_position_closed proves the account flat with no pending orders. The source
    stop-loss/take-profit exits are kept; after a restart without recorded bracket state
    they are rebuilt from avg_px_open, and a net position without a strategy position
    record is closed. Bracket exits latch (cancel open orders, keep closing reduce-only)
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: InterwovenMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _MovingAverageCrossoverSignal(
            int(config.wma_length),
            int(config.sma_length),
        )
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        if self._exit_pending or exit_hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        cross_up, cross_down = signals
        if cross_up and not is_long:
            self._set_bracket(close, is_long=True)
            self._open_or_reverse(OrderSide.BUY, close, is_short)
        elif cross_down and not is_short:
            self._set_bracket(close, is_long=False)
            self._open_or_reverse(OrderSide.SELL, close, is_long)

    def _open_or_reverse(self, side: OrderSide, price: float, opposite_open: bool) -> None:
        if opposite_open:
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
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._stop_price <= 0.0:
            # Restart without recorded bracket state: rebuild from the actual average entry.
            self._set_bracket(entry, is_long=is_long)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        signals = self._signal.update(bar.close.as_double())
        if not trade:
            return None
        return signals

    def _set_bracket(self, entry_price: float, *, is_long: bool) -> None:
        stop = float(self.config.stop_loss_pct) / 100.0
        take_profit = float(self.config.take_profit_pct) / 100.0
        if is_long:
            self._stop_price = entry_price * (1.0 - stop)
            self._take_profit_price = entry_price * (1.0 + take_profit)
        else:
            self._stop_price = entry_price * (1.0 + stop)
            self._take_profit_price = entry_price * (1.0 - take_profit)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._signal = _MovingAverageCrossoverSignal(
            int(self.config.wma_length),
            int(self.config.sma_length),
        )
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
