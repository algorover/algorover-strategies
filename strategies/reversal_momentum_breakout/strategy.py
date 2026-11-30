from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "reversal-momentum-breakout"


class ReversalMomentumBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the reversal momentum breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    window: PositiveInt = 20
    decay: PositiveInt = 5
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


@dataclass(frozen=True)
class BreakoutSignals:
    """Signals emitted after processing one completed bar."""

    enter_long: bool = False
    exit_long: bool = False
    enter_short: bool = False
    exit_short: bool = False


class BreakoutTracker:
    """Track rolling extremes and the source strategy's decay counters."""

    def __init__(self, window: int, decay: int) -> None:
        if window < 1:
            raise ValueError("window must be positive")
        if decay < 1:
            raise ValueError("decay must be positive")
        self.window = window
        self.decay = decay
        self._closes: deque[float] = deque(maxlen=window)
        self._lows: deque[float] = deque(maxlen=window)
        self.high_counter = 0
        self.low_counter = 0
        self.in_high_period = False
        self.in_low_period = False

    def update(self, close: float, low: float) -> BreakoutSignals:
        """Update state using the current bar and return its trading signals."""
        initialized = len(self._closes) == self.window
        new_high = initialized and close > max(self._closes)
        new_low = initialized and low < min(self._lows)

        if new_high:
            self.high_counter = self.decay
            self.in_high_period = True
        elif self.high_counter > 0:
            self.high_counter -= 1
        else:
            self.in_high_period = False

        if new_low:
            self.low_counter = self.decay
            self.in_low_period = True
        elif self.low_counter > 0:
            self.low_counter -= 1
        else:
            self.in_low_period = False

        signals = BreakoutSignals(
            enter_long=self.in_high_period and self.high_counter == self.decay,
            exit_long=self.in_high_period and self.high_counter == 0,
            enter_short=self.in_low_period and self.low_counter == self.decay,
            exit_short=self.in_low_period and self.low_counter == 0,
        )
        self._closes.append(close)
        self._lows.append(low)
        return signals

    def reset(self) -> None:
        """Clear rolling values and decay state."""
        self._closes.clear()
        self._lows.clear()
        self.high_counter = 0
        self.low_counter = 0
        self.in_high_period = False
        self.in_low_period = False


class ReversalMomentumBreakout(Strategy):
    """Trade fresh rolling close highs and rolling intrabar lows.

    A fresh high enters long and a fresh low optionally enters short. Each
    position remains active until its breakout counter expires, while another
    breakout in the same direction refreshes the counter.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. Openings are sized by the shared
      capital-fraction decision against the Runtime exposure snapshot (legacy
      whole-equity ``notional_fraction`` 1.0 = ``leverage`` 1 x ``order_fraction`` 1.0
      of initial capital). The source has no loss exit, so a ``stop_loss_pct`` stop
      from the actual average entry price is checked on completed bars; a breach
      cancels open orders and closes reduce-only through a persistent latch until flat
      with nothing pending. Flips close first and open only after
      ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: ReversalMomentumBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.tracker = BreakoutTracker(config.window, config.decay)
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
            self._update_tracker(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signals = self._update_tracker(bar)
        self._apply_direction(
            self._desired(signals), bar.high.as_double(), bar.low.as_double(),
            bar.close.as_double(),
        )

    def _desired(self, signals: BreakoutSignals) -> int | None:
        """Map the source signal order to a target stance (``None`` holds)."""
        # The source evaluates the short entry after the long entry on the same bar.
        if self.config.allow_short and signals.enter_short:
            return -1
        if signals.enter_long:
            return 1
        trade_id = self.config.instrument_id
        if self.portfolio.is_net_long(trade_id) and signals.exit_long:
            return 0
        if (
            self.portfolio.is_net_short(trade_id)
            and self.config.allow_short
            and signals.exit_short
        ):
            return 0
        return None

    def _update_tracker(self, bar: Bar) -> BreakoutSignals:
        return self.tracker.update(
            close=bar.close.as_double(),
            low=bar.low.as_double(),
        )

    # --- Strategy Refactor V3 managed execution ---------------------------------------

    def _apply_direction(
        self, desired: int | None, high: float, low: float, close: float,
    ) -> None:
        """Run the loss exit and latch, then converge on ``desired``.

        ``desired`` is 1 (long), -1 (short), 0 (flat) or ``None`` (hold). Flips close
        reduce-only first and defer the new entry until ``on_position_closed`` proves the
        account flat with nothing pending; the new side is never sized while the old one
        is open.
        """
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if desired is None or self._has_pending():
            return
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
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

        Returns True while the exit is still in progress; no entry happens on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (read from cache)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.tracker.reset()
        self._exit_pending = False
        self._deferred_entry = None
