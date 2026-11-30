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


STRATEGY_SLUG = "dynamic-breakout-trend-following"


class DynamicBreakoutTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class DynamicBreakoutTrendFollowing(Strategy):
    """Trade prior-channel breakouts with a fixed two-to-one reward ratio.

    The signal compares the current close with the highest high or lowest low
    from the preceding ``length`` bars. A same-direction breakout refreshes the
    exit reference, matching the source strategy's repeated ``strategy.exit``
    call. The source uses two-hour bars and fixed-size entries.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the fixed 1-unit size). An
    opposite breakout closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. The
    existing ``stop_loss_pct`` stop and 2x target exits cancel open orders and latch
    reduce-only closes until flat with nothing pending; a position without an exit
    reference is closed rather than held unprotected.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch.
    """

    def __init__(self, config: DynamicBreakoutTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 50:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 50")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.length))
        self._lows: deque[float] = deque(maxlen=int(config.length))
        self._entry_reference: float | None = None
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
            self._advance_channel(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        signal = self._advance_channel(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_now = False
        if in_position and self._entry_reference is None:
            # Position without an exit reference: close rather than hold unprotected.
            exit_now = True
        elif in_position:
            exit_now = self._exit_reason(
                side=1 if is_long else -1,
                entry_reference=self._entry_reference,
                open_=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                stop_loss_pct=float(self.config.stop_loss_pct),
            ) is not None
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not in_position:
            self._entry_reference = None

        if signal == 0 or self._has_pending():
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            # Same-direction breakout refreshes the exit reference (source strategy.exit).
            self._entry_reference = close
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _advance_channel(self, *, high: float, low: float, close: float) -> int:
        """Return 1 for long, -1 for short, or 0 before recording this bar."""
        signal = self._breakout_signal(
            previous_highs=tuple(self._highs),
            previous_lows=tuple(self._lows),
            close=close,
            length=int(self.config.length),
        )
        self._highs.append(high)
        self._lows.append(low)
        return signal

    @staticmethod
    def _breakout_signal(
        *,
        previous_highs: tuple[float, ...],
        previous_lows: tuple[float, ...],
        close: float,
        length: int,
    ) -> int:
        """Return the breakout direction using only fully completed prior bars."""
        if len(previous_highs) < length or len(previous_lows) < length:
            return 0
        if close > max(previous_highs[-length:]):
            return 1
        if close < min(previous_lows[-length:]):
            return -1
        return 0

    @staticmethod
    def _exit_reason(
        *,
        side: int,
        entry_reference: float,
        open_: float,
        high: float,
        low: float,
        stop_loss_pct: float,
    ) -> str | None:
        """Return ``stop`` or ``target`` when a bar crosses an active exit."""
        stop_fraction = stop_loss_pct / 100.0
        if side > 0:
            stop = entry_reference * (1.0 - stop_fraction)
            target = entry_reference * (1.0 + 2.0 * stop_fraction)
            if open_ <= stop:
                return "stop"
            if open_ >= target:
                return "target"
            stop_hit = low <= stop
            target_hit = high >= target
            if stop_hit and target_hit:
                return "target" if abs(open_ - high) < abs(open_ - low) else "stop"
        else:
            stop = entry_reference * (1.0 + stop_fraction)
            target = entry_reference * (1.0 - 2.0 * stop_fraction)
            if open_ >= stop:
                return "stop"
            if open_ <= target:
                return "target"
            stop_hit = high >= stop
            target_hit = low <= target
            if stop_hit and target_hit:
                return "stop" if abs(open_ - high) < abs(open_ - low) else "target"
        if stop_hit:
            return "stop"
        if target_hit:
            return "target"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._entry_reference = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._entry_reference = None
        self._exit_pending = False
        self._deferred_entry = None
