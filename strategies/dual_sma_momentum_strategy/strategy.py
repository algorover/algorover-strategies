from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "dual-sma-momentum-strategy"


class DualSmaMomentumStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults of FMZ strategy 439073."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_length: PositiveInt = 9
    slow_sma_length: PositiveInt = 45
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 46
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186018
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0223222


class DualSmaMomentumStrategy(Strategy):
    """Trade simultaneous close crossings of the fast and slow daily SMAs.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders (replacing the former double-size netting reversal). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualSmaMomentumStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.slow_sma_length)
        self._previous_close: float | None = None
        self._previous_fast_sma: float | None = None
        self._previous_slow_sma: float | None = None
        self._previous_low: float | None = None
        self._previous_high: float | None = None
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
            self._record_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close, fast_sma, slow_sma = self._current_values(bar)
        signal = self._signal_direction(
            close=close,
            fast_sma=fast_sma,
            slow_sma=slow_sma,
            previous_close=self._previous_close,
            previous_fast_sma=self._previous_fast_sma,
            previous_slow_sma=self._previous_slow_sma,
        )

        self._trade(signal, bar, close)
        self._store_bar(bar, close, fast_sma, slow_sma)

    def _trade(self, signal: OrderSide | None, bar: Bar, close: float) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending_orders():
            return
        if (signal == OrderSide.BUY and is_long) or (signal == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (signal, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(signal, close)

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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _record_bar(self, bar: Bar) -> None:
        """Warm indicator and previous-day state without submitting orders."""
        close, fast_sma, slow_sma = self._current_values(bar)
        self._store_bar(bar, close, fast_sma, slow_sma)

    def _current_values(self, bar: Bar) -> tuple[float, float | None, float | None]:
        """Append the close and return close, fast SMA, and slow SMA."""
        close = bar.close.as_double()
        self._closes.append(close)
        return (
            close,
            self._sma(self._closes, self.config.fast_sma_length),
            self._sma(self._closes, self.config.slow_sma_length),
        )

    @staticmethod
    def _sma(values: deque[float], length: int) -> float | None:
        """Return the trailing arithmetic mean or None before warm-up."""
        if len(values) < length:
            return None
        trailing = list(values)[-length:]
        return sum(trailing) / length

    @staticmethod
    def _signal_direction(
        *,
        close: float,
        fast_sma: float | None,
        slow_sma: float | None,
        previous_close: float | None,
        previous_fast_sma: float | None,
        previous_slow_sma: float | None,
    ) -> OrderSide | None:
        """Return a direction only when close crosses both SMAs on one bar."""
        if (
            fast_sma is None
            or slow_sma is None
            or previous_close is None
            or previous_fast_sma is None
            or previous_slow_sma is None
        ):
            return None

        crossed_above_fast = previous_close <= previous_fast_sma and close > fast_sma
        crossed_above_slow = previous_close <= previous_slow_sma and close > slow_sma
        if crossed_above_fast and crossed_above_slow:
            return OrderSide.BUY

        crossed_below_fast = previous_close >= previous_fast_sma and close < fast_sma
        crossed_below_slow = previous_close >= previous_slow_sma and close < slow_sma
        if crossed_below_fast and crossed_below_slow:
            return OrderSide.SELL
        return None

    @staticmethod
    def _source_stop_price(
        signal: OrderSide,
        previous_low: float | None,
        previous_high: float | None,
    ) -> float | None:
        """Return the source conditional stop price paired with a reversal signal."""
        if signal == OrderSide.SELL:
            return previous_low
        if signal == OrderSide.BUY:
            return previous_high
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit one managed-size entry; reversals never net through one order."""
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

    def _store_bar(
        self,
        bar: Bar,
        close: float,
        fast_sma: float | None,
        slow_sma: float | None,
    ) -> None:
        self._previous_close = close
        self._previous_fast_sma = fast_sma
        self._previous_slow_sma = slow_sma
        self._previous_low = bar.low.as_double()
        self._previous_high = bar.high.as_double()

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._previous_close = None
        self._previous_fast_sma = None
        self._previous_slow_sma = None
        self._previous_low = None
        self._previous_high = None
        self._exit_pending = False
        self._deferred_entry = None
