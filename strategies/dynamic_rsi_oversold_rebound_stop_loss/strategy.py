from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-rsi-oversold-rebound-stop-loss"


def evaluate_signals(
    rsi_value: float,
    rsi_threshold: float,
    close: float,
    previous_high: float | None,
) -> tuple[bool, bool]:
    """Return the FMZ entry and close signals as ``(buy, sell)``."""
    buy = rsi_value < rsi_threshold
    sell = previous_high is not None and close > previous_high
    return buy, sell


class DynamicRsiOversoldReboundStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 8
    rsi_threshold: PositiveFloat = 28.0
    stop_loss_percent: PositiveFloat = 5.0
    max_entries: PositiveInt = 2
    warmup_days: PositiveInt = 16
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.9


class DynamicRsiOversoldReboundStopLoss(Strategy):
    """Long oversold RSI rebounds with a close-break exit and percent stop.

    The source runs on daily bars. Every close with RSI below the threshold
    refreshes the stop from that close and may add a long entry up to the
    source pyramiding limit. A close above the previous bar high exits the
    complete long position.

    Every opening order (first entry and each add) goes through one shared
    managed capital-fraction decision with the Runtime exposure snapshot, so an
    add counts the filled position and reserved opening orders. Adds form a
    bounded cross-event pyramid: at most one opening order per bar, none while an
    order is pending, and at most ``max_entries`` per position (validated as
    ``order_fraction * max_entries <= max_total_exposure_fraction``). Stop and
    close-break exits cancel open orders and latch reduce-only closes of the
    actual position until flat with nothing pending; no entry is placed while
    the latch is active.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    quantity; positive stop_loss_percent bound, scaled stop comparison with an
    average-entry fallback after restart, and persistent exit latch.
    """

    def __init__(self, config: DynamicRsiOversoldReboundStopLossConfig) -> None:
        super().__init__(config)
        if config.rsi_threshold > 50.0:
            raise ValueError("rsi_threshold must be <= 50")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction * max_entries exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_high: float | None = None
        self._stop_reference: float | None = None
        self._entry_count = 0
        self._exit_pending = False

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
            self._advance_history(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        # An exit in progress keeps closing the actual position; no entry meanwhile.
        if self._exit_pending:
            if self._latch_exit(is_long):
                self._previous_high = high
                self._rsi.update_raw(close)
                return
            is_long = False

        # A stop created on an earlier close is active throughout this bar.
        if is_long and self._stop_hit(low):
            self._close_position(True)
            self._previous_high = high
            self._rsi.update_raw(close)
            return

        if not is_long and not self._has_pending():
            self._entry_count = 0

        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            self._previous_high = high
            return

        buy, sell = evaluate_signals(
            rsi_value=float(self._rsi.value),
            rsi_threshold=float(self.config.rsi_threshold),
            close=close,
            previous_high=self._previous_high,
        )

        # Pine refreshes strategy.exit on every buy signal, even at the cap.
        if buy:
            self._stop_reference = close
            if self._entry_count < int(self.config.max_entries) and not self._has_pending():
                if self._enter_long(close):
                    self._entry_count += 1

        if sell and (is_long or self._entry_count > 0):
            # Re-read the position: an entry submitted on this bar may already be filled.
            self._close_position(self.portfolio.is_net_long(self.config.instrument_id))

        self._previous_high = high

    def _advance_history(self, bar: Bar) -> None:
        self._rsi.update_raw(bar.close.as_double())
        self._previous_high = bar.high.as_double()

    def _has_pending(self) -> bool:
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

    def _stop_hit(self, low: float) -> bool:
        """Source stop below the latest buy-signal close; average entry after a restart."""
        reference = self._stop_reference
        if reference is None:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            reference = float(positions[0].avg_px_open)
        if reference <= 0.0:
            return True
        return low * 100.0 <= reference * (100.0 - float(self.config.stop_loss_percent))

    def _enter_long(self, price: float) -> bool:
        """Submit one managed-size entry and return whether submission was possible."""
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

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

    def _close_position(self, in_position: bool) -> None:
        self._entry_count = 0
        self._stop_reference = None
        self._latch_exit(in_position)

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
        self._entry_count = 0
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._previous_high = None
        self._stop_reference = None
        self._entry_count = 0
        self._exit_pending = False
