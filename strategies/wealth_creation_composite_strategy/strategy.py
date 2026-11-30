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
from nautilus_trader.indicators import MovingAverageType, SimpleMovingAverage, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "wealth-creation-composite-strategy"


def reversal_123_state(
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast_stochastic: float,
    slow_stochastic: float,
    level: float,
    previous_state: int,
) -> int:
    """Return the persistent Pine Reversal123 state for one completed bar."""
    if (
        close_two_bars_ago < previous_close
        and close > previous_close
        and fast_stochastic < slow_stochastic
        and fast_stochastic > level
    ):
        return 1
    if (
        close_two_bars_ago > previous_close
        and close < previous_close
        and fast_stochastic > slow_stochastic
        and fast_stochastic < level
    ):
        return -1
    return previous_state


def awesome_state(current_ac: float, previous_ac: float, previous_state: int) -> int:
    """Return the persistent accelerator-oscillator direction for one bar."""
    if current_ac > previous_ac:
        return 1
    if current_ac < previous_ac:
        return -1
    return previous_state


def composite_position(reversal_state: int, ac_state: int, reverse: bool) -> int:
    """Return 1, -1, or 0 after combining both source strategy states."""
    position = reversal_state if reversal_state == ac_state else 0
    return -position if reverse else position


class WealthCreationCompositeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_length: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    ac_slow_length: PositiveInt = 34
    ac_fast_length: PositiveInt = 5
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class WealthCreationCompositeStrategy(Strategy):
    """Combine the persistent 123 Reversal and accelerator-oscillator signals.

    FMZ strategy 430763 runs on one-hour bars. A position is held only while both
    component states agree, closed when they disagree, and flipped when they agree
    in the opposite direction. The source defines no stop-loss or take-profit.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 1.0 maps to ``order_fraction`` 1.0 at leverage 1,
    envelope 1.0). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar low/high breaches the percentage from the actual
    average entry, then latches (cancel orders, keep closing) until flat with nothing
    pending; a net position without a strategy position record is closed the same way. A
    flip closes first and opens the new side only once flat with nothing pending.
    """

    def __init__(self, config: WealthCreationCompositeStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stochastic_length),
            int(config.stochastic_d_length),
            int(config.stochastic_k_smoothing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._mid_fast = SimpleMovingAverage(int(config.ac_fast_length))
        self._mid_slow = SimpleMovingAverage(int(config.ac_slow_length))
        self._ac_smooth = SimpleMovingAverage(int(config.ac_fast_length))
        self._closes: deque[float] = deque(maxlen=3)
        self._previous_ac: float | None = None
        self._reversal_state = 0
        self._ac_state = 0
        self._exit_pending = False
        self._deferred_entry: tuple | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if position == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return

        close = bar.close.as_double()
        side = None
        closing = False
        if position == 1 and not is_long:
            side, closing = OrderSide.BUY, is_short
        elif position == -1 and not is_short:
            side, closing = OrderSide.SELL, is_long
        if side is None:
            return
        if closing:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> int:
        """Advance all indicators and return the current composite position state."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        midpoint = (high + low) / 2.0

        self._stoch.update_raw(high, low, close)
        self._mid_fast.update_raw(midpoint)
        self._mid_slow.update_raw(midpoint)

        current_ac = None
        if self._mid_fast.initialized and self._mid_slow.initialized:
            ao = float(self._mid_fast.value) - float(self._mid_slow.value)
            self._ac_smooth.update_raw(ao)
            if self._ac_smooth.initialized:
                current_ac = ao - float(self._ac_smooth.value)

        self._closes.append(close)
        if len(self._closes) == 3 and self._stoch.initialized:
            self._reversal_state = reversal_123_state(
                self._closes[0],
                self._closes[1],
                self._closes[2],
                float(self._stoch.value_k),
                float(self._stoch.value_d),
                float(self.config.stochastic_level),
                self._reversal_state,
            )

        if current_ac is not None:
            if self._previous_ac is not None:
                self._ac_state = awesome_state(current_ac, self._previous_ac, self._ac_state)
            self._previous_ac = current_ac

        return composite_position(self._reversal_state, self._ac_state, self.config.reverse)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._stoch.reset()
        self._mid_fast.reset()
        self._mid_slow.reset()
        self._ac_smooth.reset()
        self._closes.clear()
        self._previous_ac = None
        self._reversal_state = 0
        self._ac_state = 0
        self._exit_pending = False
        self._deferred_entry = None
