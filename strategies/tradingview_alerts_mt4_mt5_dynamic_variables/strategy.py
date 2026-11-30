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
from nautilus_trader.model.position import Position
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "tradingview-alerts-mt4-mt5-dynamic-variables"


@dataclass(frozen=True)
class StochasticDecision:
    """Return the completed-bar signal and the pivot-derived stop price."""

    enter_long: bool = False
    enter_short: bool = False
    stop_price: float | None = None
    k: float | None = None
    d: float | None = None


def evaluate_stochastic_crossover(
    *,
    previous_k: float,
    previous_d: float,
    k: float,
    d: float,
    current_low: float,
    current_high: float,
    pivot_low: float | None,
    pivot_high: float | None,
) -> StochasticDecision:
    """Translate the Pine crossover, threshold, and stop expressions."""
    enter_long = previous_k <= previous_d and k > d and k < 80.0
    enter_short = previous_k >= previous_d and k < d and k > 20.0
    if enter_long:
        stop = None if pivot_low is None else min(current_low, pivot_low)
    elif enter_short:
        stop = None if pivot_high is None else max(current_high, pivot_high)
    else:
        stop = None
    return StochasticDecision(enter_long, enter_short, stop, k, d)


class StochasticSignalEngine:
    """Calculate Pine-style stochastic averages and confirmed one-bar pivots."""

    def __init__(self, *, k_period: int, d_period: int, smooth_k: int) -> None:
        self.k_period = k_period
        self.d_period = d_period
        self.smooth_k = smooth_k
        self.highs: deque[float] = deque(maxlen=k_period)
        self.lows: deque[float] = deque(maxlen=k_period)
        self.raw_k_values: deque[float] = deque(maxlen=smooth_k)
        self.k_values: deque[float] = deque(maxlen=d_period)
        self.recent_highs: deque[float] = deque(maxlen=3)
        self.recent_lows: deque[float] = deque(maxlen=3)
        self.last_pivot_high: float | None = None
        self.last_pivot_low: float | None = None
        self.previous: tuple[float, float] | None = None

    def update(self, *, high: float, low: float, close: float) -> StochasticDecision:
        self.recent_highs.append(high)
        self.recent_lows.append(low)
        if len(self.recent_highs) == 3:
            if self.recent_highs[1] > self.recent_highs[0] and self.recent_highs[1] > high:
                self.last_pivot_high = self.recent_highs[1]
            if self.recent_lows[1] < self.recent_lows[0] and self.recent_lows[1] < low:
                self.last_pivot_low = self.recent_lows[1]

        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.k_period:
            return StochasticDecision()
        price_range = max(self.highs) - min(self.lows)
        if price_range == 0.0:
            return StochasticDecision()
        self.raw_k_values.append(100.0 * (close - min(self.lows)) / price_range)
        if len(self.raw_k_values) < self.smooth_k:
            return StochasticDecision()
        k = sum(self.raw_k_values) / self.smooth_k
        self.k_values.append(k)
        if len(self.k_values) < self.d_period:
            return StochasticDecision(k=k)
        d = sum(self.k_values) / self.d_period
        if self.previous is None:
            self.previous = (k, d)
            return StochasticDecision(k=k, d=d)
        decision = evaluate_stochastic_crossover(
            previous_k=self.previous[0],
            previous_d=self.previous[1],
            k=k,
            d=d,
            current_low=low,
            current_high=high,
            pivot_low=self.last_pivot_low,
            pivot_high=self.last_pivot_high,
        )
        self.previous = (k, d)
        return decision


class TradingviewAlertsMt4Mt5DynamicVariablesStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 365389 stochastic crossover strategy configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-INTERNAL"
    take_profit_distance: PositiveInt = 400
    partial_profit_distance: PositiveInt = 150
    k_period: PositiveInt = 13
    d_period: PositiveInt = 3
    smooth_k: PositiveInt = 4
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0007623
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00092


class TradingviewAlertsMt4Mt5DynamicVariablesStrategy(Strategy):
    """Trade FMZ 365389 from completed 15-minute stochastic signals.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source fixed
    ``order_quantity`` 1 SOL maps to ``order_fraction`` 0.0007623 of ``initial_capital``
    100000 at leverage 1 (median SOLUSDT daily close 76.23 over 2026-06-13..2026-09-11).
    The pivot stop can be missing (no confirmed pivot) and is lost on restart, so an added
    ``stop_loss_pct`` breach from the actual average fill (``avg_px_open``) on a completed
    bar cancels open orders and closes reduce-only through a persistent latch until flat
    with nothing pending; a position without a strategy record is closed the same way.
    An opposite signal still closes first and enters on a later flat bar.
    """

    def __init__(self, config: TradingviewAlertsMt4Mt5DynamicVariablesStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.instrument: Instrument | None = None
        self.signal = self._new_signal()
        self.pending_side: OrderSide | None = None
        self.pending_stop: float | None = None
        self.active_stop: float | None = None
        self.partial_taken = False
        self._exit_pending = False
        self._deferred_entry = None

    def _new_signal(self) -> StochasticSignalEngine:
        return StochasticSignalEngine(
            k_period=self.config.k_period,
            d_period=self.config.d_period,
            smooth_k=self.config.smooth_k,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        decision = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders:
            return

        position = self._open_position()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # V3 loss exit from the actual fill; also covers a missing pivot stop and restarts.
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_exit:
            self.pending_side = None
            self.pending_stop = None
            self.active_stop = None
            if self._latch_exit(in_position):
                return
            position = None
        if position is None:
            self.active_stop = None
            self.partial_taken = False
            if self._has_pending():
                return
            side = self.pending_side
            stop = self.pending_stop
            self.pending_side = None
            self.pending_stop = None
            close = bar.close.as_double()
            if side is not None:
                self._submit_entry(side, stop, close)
            elif decision.enter_long:
                self._submit_entry(OrderSide.BUY, decision.stop_price, close)
            elif decision.enter_short:
                self._submit_entry(OrderSide.SELL, decision.stop_price, close)
            return

        if self.active_stop is None:
            self.active_stop = self.pending_stop
            self.pending_stop = None
        if self._process_protective_exit(bar, position):
            return

        opposite_side = None
        if position.is_long and decision.enter_short:
            opposite_side = OrderSide.SELL
        elif position.is_short and decision.enter_long:
            opposite_side = OrderSide.BUY
        if opposite_side is not None and not self._has_pending():
            self.pending_side = opposite_side
            self.pending_stop = decision.stop_price
            self.close_position(position, reduce_only=True)

    def _process_protective_exit(self, bar: Bar, position: Position) -> bool:
        """Apply the source stop and two profit levels to the current position."""
        assert self.instrument is not None
        entry = float(position.avg_px_open)
        tick = self.instrument.price_increment.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        stop_hit = self.active_stop is not None and (
            (position.is_long and low <= self.active_stop)
            or (position.is_short and high >= self.active_stop)
        )
        full_target = entry + self.config.take_profit_distance * tick
        partial_target = entry + self.config.partial_profit_distance * tick
        if position.is_short:
            full_target = entry - self.config.take_profit_distance * tick
            partial_target = entry - self.config.partial_profit_distance * tick
        full_hit = high >= full_target if position.is_long else low <= full_target
        partial_hit = high >= partial_target if position.is_long else low <= partial_target
        if stop_hit or full_hit:
            if not self._has_pending():
                self.close_position(position, reduce_only=True)
            return True
        if partial_hit and not self.partial_taken and not self._has_pending():
            quantity = self.instrument.make_qty(position.quantity.as_double() * 0.5, round_down=True)
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if position.is_long else OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
            )
            self.submit_order(order, position_id=position.id)
            self.partial_taken = True
            return True
        return False

    def _open_position(self) -> Position | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, stop_price: float | None, price: float) -> None:
        """Submit one managed-size market entry and retain its fixed stop."""
        if self._has_pending():
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.pending_stop = stop_price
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self.pending_side = None
        self.pending_stop = None
        self.active_stop = None
        self.partial_taken = False
        self._exit_pending = False
