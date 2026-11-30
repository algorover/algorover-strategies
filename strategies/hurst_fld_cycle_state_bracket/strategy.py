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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ohlc4(open_price: float, high: float, low: float, close: float) -> float:
    return (open_price + high + low + close) / 4.0


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_round(value: float) -> int:
    return max(1, int(value + 0.5))


@dataclass
class _FldSnapshot:
    price: float
    signal: float
    trade: float
    trend: float
    state: int


class _FldEngine:
    """Hurst FLD state machine with lagged SMA source lines."""

    def __init__(
        self,
        *,
        signal_cycle: int,
        trade_cycle: int,
        trend_cycle: int,
        fld_smoothing: int,
    ) -> None:
        self.signal_lag = _pine_round(signal_cycle / 2.0)
        self.trade_lag = _pine_round(trade_cycle / 2.0)
        self.trend_lag = _pine_round(trend_cycle / 2.0)
        self._sma_window = max(1, fld_smoothing)
        self._sma_values: deque[float] = deque(maxlen=self._sma_window)
        max_lag = max(self.signal_lag, self.trade_lag, self.trend_lag)
        self._fld_history: deque[float] = deque(maxlen=max_lag + 2)
        self._state = 0
        self._prev_snapshot: _FldSnapshot | None = None

    def update(self, source: float) -> _FldSnapshot | None:
        self._sma_values.append(source)
        if len(self._sma_values) < self._sma_window:
            return None
        fld_out = sum(self._sma_values) / len(self._sma_values)
        self._fld_history.append(fld_out)
        max_lag = max(self.signal_lag, self.trade_lag, self.trend_lag)
        if len(self._fld_history) <= max_lag:
            return None

        items = list(self._fld_history)
        signal = items[-1 - self.signal_lag]
        trade = items[-1 - self.trade_lag]
        trend = items[-1 - self.trend_lag]
        price = source

        if signal > trade and trade > trend:
            self._state = 1
        if self._state == 1 and price < signal:
            self._state = 2
        if signal < trade and trade > trend:
            self._state = 3
        if self._state == 3 and price < signal:
            self._state = 4
        if signal < trade and trade < trend:
            self._state = 5
        if self._state == 5 and price < signal:
            self._state = 6
        if signal > trade and trade < trend:
            self._state = 7
        if self._state == 7 and price < signal:
            self._state = 8

        snapshot = _FldSnapshot(
            price=price,
            signal=signal,
            trade=trade,
            trend=trend,
            state=self._state,
        )
        self._prev_snapshot = snapshot
        return snapshot

    @property
    def prev_snapshot(self) -> _FldSnapshot | None:
        return self._prev_snapshot


STRATEGY_SLUG = "hurst-fld-cycle-state-bracket"


class HurstFldCycleStateBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_cycle: PositiveInt = 1
    trade_cycle: PositiveInt = 3
    trend_cycle: PositiveInt = 13
    fld_smoothing: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HurstFldCycleStateBracket(Strategy):
    """Hurst Future Lines of Demarcation state-gated entries with dual close triggers.

    FMZ index 5321 (Hurst-Future-Lines-of-Demarcation-Strategy.md). Pine defaults on
    10m were remapped to 1-HOUR-LAST-EXTERNAL (Binance has no 10m): signal 5→1,
    trade 20→3, trend 80→13, smoothing 5→1. Long when price crosses above the signal
    FLD in state A; short when price crosses below signal FLD in state F. Closes use
    Price vs Trade crossunder/crossover per Pine defaults.

    Changelog 2026-08-21: review 5321 — do not return after close; allow same-bar
    opposite entry after close_buy/close_sell (Pine order).

    Managed runtime: openings go only through the shared capital-fraction decision
    with the Runtime exposure snapshot. A signal against an open (or just closed)
    position closes reduce-only first and opens the new side in
    ``on_position_closed`` only once actually flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) is measured from the actual
    average fill on completed bars and latches (cancel orders, keep closing
    reduce-only) until flat with nothing pending. A net position without a strategy
    position record is closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HurstFldCycleStateBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._engine = self._new_engine()

    def _new_engine(self) -> _FldEngine:
        return _FldEngine(
            signal_cycle=int(self.config.signal_cycle),
            trade_cycle=int(self.config.trade_cycle),
            trend_cycle=int(self.config.trend_cycle),
            fld_smoothing=int(self.config.fld_smoothing),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev = self._engine.prev_snapshot
        current = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._latch_exit(is_long or is_short)
            return
        if prev is None or current is None or self._has_pending():
            return

        close_long = is_long and crossed_under(
            prev.price,
            prev.trade,
            current.price,
            current.trade,
        )
        close_short = is_short and crossed_over(
            prev.price,
            prev.trade,
            current.price,
            current.trade,
        )
        closing = close_long or close_short
        if closing:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if close_long:
                is_long = False
            if close_short:
                is_short = False

        buy = (
            current.state == 1
            and crossed_over(prev.price, prev.signal, current.price, current.signal)
        )
        sell = (
            current.state == 6
            and crossed_under(prev.price, prev.signal, current.price, current.signal)
        )
        close = bar.close.as_double()
        if buy and not is_long:
            self._enter_or_defer(OrderSide.BUY, close, opposite_open=is_short, closing=closing)
        elif sell and not is_short:
            self._enter_or_defer(OrderSide.SELL, close, opposite_open=is_long, closing=closing)

    def _enter_or_defer(
        self, side: OrderSide, price: float, *, opposite_open: bool, closing: bool,
    ) -> None:
        if opposite_open or closing:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            if opposite_open:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _advance(self, bar: Bar) -> _FldSnapshot | None:
        return self._engine.update(
            ohlc4(
                bar.open.as_double(),
                bar.high.as_double(),
                bar.low.as_double(),
                bar.close.as_double(),
            )
        )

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

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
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
        self._engine = self._new_engine()
        self._exit_pending = False
        self._deferred_entry = None
