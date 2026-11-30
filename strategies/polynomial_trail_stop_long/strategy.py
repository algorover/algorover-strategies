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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "polynomial-trail-stop-long"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class PolynomialTrailStopLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    decrement: PositiveFloat = 0.1
    polynomial_degree: PositiveFloat = 2.0
    sma_period: PositiveInt = 20
    min_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class PolynomialTrailStopLong(Strategy):
    """SMA crossover long with polynomial ratcheting trailing stop.

    FMZ index 4343 (Polynomial-Trailing-Stop-Strategy.md). Enter long on bullish SMA
    crossover; at entry lock period minimum low as stop base; each bar in position
    raises stop line by ``decrement * bars_held^degree``. Exit on Pine
    ``crossover(hl, close)`` (trail line crosses above close). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. 2026-08-19: exit uses prev trail/close vs current trail/close;
    entry bar trail uses ``num=1`` per Pine ``opentrades`` increment.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy 30% of account balance maps to ``order_fraction``
    0.3 at leverage 1). The polynomial trail exit is kept. Because the trail is local
    bar state that a restart rebuilds from the period low, the added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: PolynomialTrailStopLongConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._lows: deque[float] = deque(maxlen=int(config.min_period))
        self._prev_close: float | None = None
        self._prev_sma: float | None = None
        self._stop_base = 0.0
        self._bars_in_position = 0
        self._trail_line = 0.0
        self._prev_trail_line: float | None = None
        self._exit_pending = False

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if (self._exit_pending or stop_hit) and self._latch_exit(in_position):
            # Keep indicators continuous while the exit is in progress; no entry.
            self._advance(bar, trade=False)
            return
        if self._has_pending():
            return
        self._advance(bar, trade=True)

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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._lows.append(low)
        self._sma.update_raw(close)
        if not self._sma.initialized or len(self._lows) < int(self.config.min_period):
            self._prev_close = close
            self._prev_sma = float(self._sma.value) if self._sma.initialized else None
            return

        sma = float(self._sma.value)
        period_min = min(self._lows)
        was_long = False
        if trade:
            was_long = self.portfolio.is_net_long(self.config.instrument_id)

        if was_long:
            self._bars_in_position += 1
            self._trail_line = self._stop_base + float(self.config.decrement) * (
                float(self._bars_in_position) ** float(self.config.polynomial_degree)
            )
            if (
                trade
                and self._prev_trail_line is not None
                and self._prev_close is not None
                and self._prev_trail_line <= self._prev_close
                and self._trail_line > close
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                was_long = False
                self._bars_in_position = 0
                self._trail_line = period_min
                self._stop_base = period_min
        else:
            self._bars_in_position = 0
            self._stop_base = period_min
            self._trail_line = period_min

        entry_cross = (
            self._prev_close is not None
            and self._prev_sma is not None
            and self._prev_close < self._prev_sma
            and close > sma
        )
        if trade and entry_cross and not was_long:
            self._stop_base = period_min
            # Pine increments num on the entry bar (strategy.opentrades != 0 → num += 1).
            self._bars_in_position = 1
            self._trail_line = self._stop_base + float(self.config.decrement) * (
                float(self._bars_in_position) ** float(self.config.polynomial_degree)
            )
            self._enter(OrderSide.BUY, close)

        self._prev_trail_line = self._trail_line
        self._prev_close = close
        self._prev_sma = sma

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._sma.reset()
        self._lows.clear()
        self._prev_close = None
        self._prev_sma = None
        self._stop_base = 0.0
        self._bars_in_position = 0
        self._trail_line = 0.0
        self._prev_trail_line = None
