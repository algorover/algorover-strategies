from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "double-bottom-top-hunter"


class DoubleBottomTopHunterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 100
    lookback: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DoubleBottomTopHunter(Strategy):
    """Double bottom / double top pattern entries with range breakout exits.

    FMZ index 3016 (Price-Pattern-Based-Double-Bottom-and-Top-Automated-Trading-Strategy.md).
    Executable Pine v5: long on double bottom (current low equals rolling min and
    matches prior valuewhen low); short on double top; close long when rolling
    high exceeds prior range high while low breaks range low (and symmetric for
    shorts). Source backtest period 3m; bar_type 3-MINUTE-LAST-EXTERNAL.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (``order_fraction`` replaces the old balance-based
    ``notional_fraction``). An opposite pattern, or a same-bar re-entry after a range
    exit, closes reduce-only first and defers the new side until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DoubleBottomTopHunterConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._lows: deque[float] = deque()
        self._highs: deque[float] = deque()
        self._prev_low_match: float | None = None
        self._prev_high_match: float | None = None
        self._range_low1 = 0.0
        self._range_high1 = 0.0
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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._update_state(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._risk_guard(bar.high.as_double(), bar.low.as_double()):
            return
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if signals["close_long"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if signals["close_short"] and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if signals["long"] and not is_long:
            self._open_when_flat(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            self._open_when_flat(OrderSide.SELL, close)

    def _update_state(self, bar: Bar) -> dict[str, bool] | None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._lows.append(low)
        self._highs.append(high)
        n = int(self.config.length)
        lb = int(self.config.lookback)
        if len(self._lows) < n:
            return None

        low_window = list(self._lows)[-n:]
        high_window = list(self._highs)[-n:]
        low1 = min(low_window)
        high1 = max(high_window)

        low2 = self._prev_low_match
        high2 = self._prev_high_match

        lookback_lows = list(self._lows)[-lb:]
        lookback_highs = list(self._highs)[-lb:]

        double_bottom = (
            low == low1 and min(lookback_lows) == low1 and low2 is not None and low == low2
        )
        double_top = (
            high == high1 and max(lookback_highs) == high1 and high2 is not None and high == high2
        )

        if low == low1:
            self._prev_low_match = low
        if high == high1:
            self._prev_high_match = high

        prev_low1 = self._range_low1
        prev_high1 = self._range_high1
        self._range_low1 = low1
        self._range_high1 = high1

        close_long = max(high_window) > prev_high1 and low < prev_low1 if prev_low1 > 0 else False
        close_short = min(low_window) < prev_low1 and high > prev_high1 if prev_low1 > 0 else False

        return {
            "long": double_bottom,
            "short": double_top,
            "close_long": close_long,
            "close_short": close_short,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _risk_guard(self, high: float, low: float) -> bool:
        """Apply the loss exit and exit latch; True while an exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open_when_flat(self, side: OrderSide, price: float) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, price)
            return
        self._deferred_entry = (side, price)
        if not self._has_pending():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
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
        self._lows.clear()
        self._highs.clear()
        self._prev_low_match = None
        self._prev_high_match = None
        self._range_low1 = 0.0
        self._range_high1 = 0.0
        self._exit_pending = False
        self._deferred_entry = None
