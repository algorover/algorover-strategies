from __future__ import annotations

from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._signal.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)


STRATEGY_SLUG = "macd-session-cross-bracket"


class MacdSessionCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.015
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdSessionCrossBracket(Strategy):
    """MACD cross entries during London/NY sessions with percent brackets.

    FMZ index 3782 (Multi-Timeframe-Market-Momentum-Crossover-Strategy.md).
    Short on signal-over-MACD cross above zero; long on signal-under-MACD cross below zero;
    only during London 08:00-17:00 or New York 13:30-20:00 UTC. Pine ``10/15 * mintick``
    brackets converted to ``stop_loss_pct``/``take_profit_pct``. Source ``period: 1h``
    (``basePeriod: 15m`` unused) → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: the legacy ``notional_fraction`` 0.3 of account balance maps
    to ``order_fraction`` 0.3 of ``initial_capital`` at leverage 1; opening orders go
    only through the shared managed capital-fraction decision with the Runtime
    exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The source percent bracket (anchored at the entry signal close) is
    kept as the loss exit; a hit cancels open orders and latches reduce-only closing
    until flat with nothing pending, with no entry on that path. A position without a
    strategy position record is closed; with a record but no bracket state (for
    example after a restart) the bracket is rebuilt from ``avg_px_open``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal and bracket exit latch.
    """

    def __init__(self, config: MacdSessionCrossBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _MacdEmaSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        if self._has_pending() and not self._exit_pending:
            # Source skips the whole bar (indicators included) while orders are pending.
            return
        signals = self._advance(bar, trade=True)
        long_sig, short_sig = signals if signals is not None else (False, False)
        self._trade(bar, long_sig, short_sig)

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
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

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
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

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source bracket; no record closes, missing state rebuilds from avg entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_brackets(entry, is_long=is_long)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _set_brackets(self, anchor: float, *, is_long: bool) -> None:
        stop_pct = float(self.config.stop_loss_pct)
        take_pct = float(self.config.take_profit_pct)
        if is_long:
            self._stop_price = anchor * (1.0 - stop_pct)
            self._take_profit_price = anchor * (1.0 + take_pct)
        else:
            self._stop_price = anchor * (1.0 + stop_pct)
            self._take_profit_price = anchor * (1.0 - take_pct)

    def _in_session(self, ts_event: int) -> bool:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        minutes = dt.hour * 60 + dt.minute
        london = 8 * 60 <= minutes <= 17 * 60
        ny = (13 * 60 + 30) <= minutes <= 20 * 60
        return london or ny

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._macd.update(close)
        if not self._macd.initialized:
            return None
        macd_line = self._macd.line
        signal_line = self._macd.signal
        long_sig = short_sig = False
        if trade and self._in_session(bar.ts_event):
            short_sig = (
                _crossed_over(prev_signal, prev_macd, signal_line, macd_line)
                and macd_line > 0.0
            )
            long_sig = (
                _crossed_under(prev_signal, prev_macd, signal_line, macd_line)
                and macd_line < 0.0
            )
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return None
        return long_sig, short_sig

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_brackets(price, is_long=side == OrderSide.BUY)

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd = _MacdEmaSignal(
            int(self.config.macd_fast),
            int(self.config.macd_slow),
            int(self.config.macd_signal),
        )
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
