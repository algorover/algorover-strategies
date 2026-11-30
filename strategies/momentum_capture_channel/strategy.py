from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class ChannelDecision:
    """A desired position after evaluating one completed bar."""

    target_side: str
    reason: str


class MomentumCaptureSignalState:
    """Evaluate the FMZ channel rules using completed OHLC bars."""

    def __init__(
        self,
        high_period: int,
        low_period: int,
        long_only: bool,
        stop_loss_pct: float,
        use_stop_loss: bool,
    ) -> None:
        self.high_period = high_period
        self.low_period = low_period
        self.long_only = long_only
        self.stop_loss_pct = stop_loss_pct
        self.use_stop_loss = use_stop_loss
        self.history: deque[tuple[float, float]] = deque(
            maxlen=max(high_period, low_period),
        )

    @property
    def initialized(self) -> bool:
        """Return whether both previous-bar channel windows are complete."""
        return len(self.history) >= self.history.maxlen

    def update(
        self,
        high: float,
        low: float,
        close: float,
        position_side: str | None,
        entry_price: float | None,
    ) -> ChannelDecision | None:
        """Return a target side, where FLAT means close without reversal."""
        if not self.initialized:
            self.history.append((high, low))
            return None

        previous = list(self.history)
        previous_high = max(item[0] for item in previous[-self.high_period :])
        previous_low = min(item[1] for item in previous[-self.low_period :])
        recent_highs = [item[0] for item in previous[-(self.high_period - 1) :]] if self.high_period > 1 else []
        recent_lows = [item[1] for item in previous[-(self.low_period - 1) :]] if self.low_period > 1 else []
        current_high = max([high, *recent_highs])
        current_low = min([low, *recent_lows])
        baseline = (current_high + current_low) / 2.0

        target_side = position_side
        reason: str | None = None

        # Active fixed stops are evaluated from the completed bar extremes.
        if self.use_stop_loss and entry_price is not None:
            stop_fraction = self.stop_loss_pct / 100.0
            if position_side == "LONG" and low <= entry_price * (1.0 - stop_fraction):
                target_side = None
                reason = "stop_loss"
            elif position_side == "SHORT" and high >= entry_price * (1.0 + stop_fraction):
                target_side = None
                reason = "stop_loss"

        # This sequence mirrors the source order: long rules precede short rules.
        if close > previous_high:
            target_side = "LONG"
            reason = "upper_breakout"
        if close < baseline and target_side == "LONG":
            target_side = None
            reason = "long_baseline_exit"
        if not self.long_only:
            if close < previous_low:
                target_side = "SHORT"
                reason = "lower_breakout"
            if close > baseline and target_side == "SHORT":
                target_side = None
                reason = "short_baseline_exit"

        self.history.append((high, low))
        normalized_target = target_side or "FLAT"
        if normalized_target == (position_side or "FLAT"):
            return None
        return ChannelDecision(normalized_target, reason or "position_change")


STRATEGY_SLUG = "momentum-capture-channel"


class MomentumCaptureChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 435981."""

    instrument_id: InstrumentId
    bar_type: BarType
    high_period: PositiveInt = 10
    low_period: PositiveInt = 10
    long_only: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class MomentumCaptureChannel(Strategy):
    """Donchian-style momentum channel migrated from PineScript.

    Strategy Refactor V3: the source ``allocation_pct`` of account equity is
    replaced by the shared managed capital-fraction decision with the Runtime
    exposure snapshot (legacy 100% of equity maps to ``order_fraction`` 0.1 at
    the venue leverage 10). A reversal closes reduce-only first and opens the
    opposite side only once ``on_position_closed`` proves the account flat with
    nothing pending (same bar only). The source's optional fixed stop
    (``use_stop_loss``, off by default and measured from the signal close) is
    replaced by an always-on ``stop_loss_pct`` from the actual average entry
    price on completed bars; a breach cancels open orders and closes reduce-only
    through a latch until flat with nothing pending. A net position without a
    strategy position record (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, always-on stop_loss_pct and exit latch; ``allocation_pct`` and
    ``use_stop_loss`` removed.
    """

    def __init__(self, config: MomentumCaptureChannelConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        # The stop is evaluated by the strategy from the actual average entry price.
        self.signal_state = MomentumCaptureSignalState(
            config.high_period,
            config.low_period,
            config.long_only,
            config.stop_loss_pct,
            False,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._evaluate_bar(data, submit=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._evaluate_bar(bar, submit=True)

    def _evaluate_bar(self, bar: Bar, submit: bool) -> None:
        position_side: str | None = None
        if submit:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None
            if self.portfolio.is_net_long(self.config.instrument_id):
                position_side = "LONG"
            elif self.portfolio.is_net_short(self.config.instrument_id):
                position_side = "SHORT"

        close = bar.close.as_double()
        decision = self.signal_state.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
            position_side,
            None,
        )
        if submit:
            self._trade(bar, position_side, decision)

    def _trade(self, bar: Bar, position_side: str | None, decision: ChannelDecision | None) -> None:
        in_position = position_side is not None
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=position_side == "LONG",
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            position_side = None
        if decision is not None:
            self._set_target(decision.target_side, bar.close.as_double(), position_side)

    def _set_target(
        self,
        target_side: str,
        reference_price: float,
        position_side: str | None,
    ) -> None:
        side = OrderSide.BUY if target_side == "LONG" else OrderSide.SELL
        if position_side is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if target_side != "FLAT":
                # The opposite entry waits until the close proves the account flat.
                self._deferred_entry = (side, reference_price)
            return
        if target_side != "FLAT":
            self._enter(side, reference_price)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        if price <= 0.0:
            return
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Missing strategy position record (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
