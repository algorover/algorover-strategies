from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import DonchianChannel
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "dual-channel-donchian-breakout"


def breakout_action(close: float, previous_upper: float, previous_lower: float) -> str | None:
    """Return the source-equivalent action for a completed bar.

    A lower-channel break takes precedence when both boundaries are equal. The
    source submits a long entry and then closes that entry in this edge case,
    leaving no position after both instructions are processed.
    """
    if close <= previous_lower:
        return "close"
    if close >= previous_upper:
        return "buy"
    return None


class DualChannelDonchianBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only dual-channel Donchian strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    upper_period: PositiveInt = 20
    lower_period: PositiveInt = 20
    offset_bars: int = 0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023


class DualChannelDonchianBreakout(Strategy):
    """Enter above the prior upper channel and exit below the prior lower channel.

    Strategy Refactor V3 (2026-09-25): the long entry is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``quantity``). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualChannelDonchianBreakoutConfig) -> None:
        super().__init__(config)
        if config.offset_bars < 0:
            raise ValueError("offset_bars must be non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

        self.instrument: Instrument | None = None
        self.upper_channel = DonchianChannel(config.upper_period)
        self.lower_channel = DonchianChannel(config.lower_period)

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
            self._update_channels(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # Capture the prior completed channels before adding the current bar.
        channels_ready = self.upper_channel.initialized and self.lower_channel.initialized
        previous_upper = self.upper_channel.upper
        previous_lower = self.lower_channel.lower
        self._update_channels(bar)
        self._deferred_entry = None
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()):
            return
        if not channels_ready:
            return
        if self._has_pending():
            return

        action = breakout_action(bar.close.as_double(), previous_upper, previous_lower)
        if self.portfolio.is_net_long(self.config.instrument_id):
            if action == "close":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # The FMZ source is long-only and never reverses into a short position.
        if self.portfolio.is_net_short(self.config.instrument_id):
            return
        if action == "buy":
            self._open(OrderSide.BUY, bar.close.as_double())

    def _update_channels(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.upper_channel.update_raw(high, low)
        self.lower_channel.update_raw(high, low)

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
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
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry deferred."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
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
        """Size one opening order from the Runtime exposure snapshot."""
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
        self._exit_pending = False
        self._deferred_entry = None
        self.upper_channel.reset()
        self.lower_channel.reset()
