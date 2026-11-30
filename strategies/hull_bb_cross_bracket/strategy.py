from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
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

import math
from collections import deque
from statistics import pstdev

from nautilus_trader.indicators import SimpleMovingAverage

STRATEGY_SLUG = "hull-bb-cross-bracket"


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class HullBbCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 3
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 0.05
    trail_activation_pct: PositiveFloat = 0.02
    trail_offset_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HullBbCrossBracket(Strategy):
    """Hull MA crossing Bollinger bands with percent bracket exits.

    FMZ index 3346 (Crossing-Strategy-Between-Bollinger-Bands-and-Hull-Indicator.md).
    Pine long ``crossover(n1, lower)``; short ``crossunder(n1, upper)`` where ``n1`` is
    the Hull series. Bracket exits use Pine ``profit=500*10`` / ``loss=500*10`` converted
    to ``take_profit_pct`` / ``stop_loss_pct`` = 0.05; trail ``200*10`` / ``100*10`` →
    ``trail_activation_pct`` 0.02 / ``trail_offset_pct`` 0.01. Source ``period: 30m`` →
    ``30-MINUTE-LAST-EXTERNAL``. The ``*_pct`` parameters are fractions (0.05 = 5%).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite crossing closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. Bracket and trailing exits cancel open orders and close
    reduce-only through a latch until flat with nothing pending; they are checked on every
    completed bar (also during warm-up after a restart). Missing entry state is rebuilt
    from the actual average entry price; a net position without a strategy position record
    is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart rebuild.
    """

    def __init__(self, config: HullBbCrossBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.001 and below 1")
        if not 0.001 <= config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be a fraction of at least 0.001 and below 1")
        if config.trail_offset_pct >= 1.0:
            raise ValueError("trail_offset_pct must be below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hull = int(config.hull_period)
        self._hull_half = max(1, round(hull / 2))
        self._hull_full = hull
        self._hull_sqrt = max(1, round(math.sqrt(hull)))
        hist = max(int(config.bb_length), hull * 4) + 5
        self._closes: deque[float] = deque(maxlen=hist)
        self._diff_hist: deque[float] = deque(maxlen=hist)
        self._basis = SimpleMovingAverage(int(config.bb_length))
        self._bb_closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._prev_hull: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
        self._trail_stop_price = 0.0
        self._trail_active = False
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
        prior_hull = self._prev_hull
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        signals = self._advance(bar, trade=True)
        side = None
        if not (signals is None or prior_hull is None or prior_upper is None or prior_lower is None):
            _, _, upper, lower = signals
            hull = self._hull_value()
            if hull is not None:
                if crossed_over(prior_hull, prior_lower, hull, lower):
                    side = OrderSide.BUY
                elif crossed_under(prior_hull, prior_upper, hull, upper):
                    side = OrderSide.SELL
        self._act(side, bar)

    def _hull_value(self) -> float | None:
        n2ma = _wma(self._closes, self._hull_half)
        nma = _wma(self._closes, self._hull_full)
        if n2ma is None or nma is None:
            return None
        return _wma(self._diff_hist, self._hull_sqrt)

    def _bands(self) -> tuple[float, float, float] | None:
        if self._basis.value is None or len(self._bb_closes) < int(self.config.bb_length):
            return None
        window = list(self._bb_closes)[-int(self.config.bb_length) :]
        dev = float(self.config.bb_mult) * pstdev(window)
        basis = float(self._basis.value)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._bb_closes.append(close)
        self._basis.update_raw(close)

        n2ma = _wma(self._closes, self._hull_half)
        nma = _wma(self._closes, self._hull_full)
        if n2ma is not None and nma is not None:
            self._diff_hist.append(2.0 * n2ma - nma)

        bands = self._bands()
        hull = self._hull_value()
        if bands is None or hull is None:
            return None

        _, upper, lower = bands
        self._prev_hull = hull
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return None
        return False, False, upper, lower

    def _act(self, side: OrderSide | None, bar: Bar) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long, close=close,
        )
        if exit_hit:
            self._reset_bracket()
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _stop_hit(self, high: float, low: float, *, is_long: bool, close: float) -> bool:
        """Percent bracket and trailing exit from the entry (or actual average) price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        entry = self._entry_price
        if entry <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._entry_price = entry

        tp = float(self.config.take_profit_pct) * 100.0
        sl = float(self.config.stop_loss_pct) * 100.0
        if is_long:
            if high * 100.0 >= entry * (100.0 + tp) or low * 100.0 <= entry * (100.0 - sl):
                return True
            gain = (close - entry) / entry
            if gain >= float(self.config.trail_activation_pct):
                candidate = close * (1.0 - float(self.config.trail_offset_pct))
                self._trail_stop_price = max(self._trail_stop_price, candidate)
                self._trail_active = True
            return self._trail_active and low <= self._trail_stop_price
        if low * 100.0 <= entry * (100.0 - tp) or high * 100.0 >= entry * (100.0 + sl):
            return True
        gain = (entry - close) / entry
        if gain >= float(self.config.trail_activation_pct):
            candidate = close * (1.0 + float(self.config.trail_offset_pct))
            self._trail_stop_price = (
                candidate if self._trail_stop_price == 0.0 else min(self._trail_stop_price, candidate)
            )
            self._trail_active = True
        return self._trail_active and high >= self._trail_stop_price

    def _reset_bracket(self) -> None:
        self._entry_price = 0.0
        self._trail_active = False
        self._trail_stop_price = 0.0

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
        self._entry_price = price
        self._trail_active = False
        self._trail_stop_price = 0.0
        return True

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_bracket()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    # --- Strategy Refactor V3 order handling ------------------------------------------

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._closes.clear()
        self._diff_hist.clear()
        self._bb_closes.clear()
        self._basis.reset()
        self._prev_hull = None
        self._prev_upper = None
        self._prev_lower = None
        self._reset_bracket()
        self._exit_pending = False
        self._deferred_entry = None
