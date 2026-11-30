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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-momentum-stance-stop-flip"

def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class DualMomentumStanceStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_length: PositiveInt = 18
    long_stop_loss_pct: PositiveFloat = 8.0
    short_stop_loss_pct: PositiveFloat = 7.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


class DualMomentumStanceStopFlip(Strategy):
    """Dual momentum stance entries with percent stop and signal-time gating.

    FMZ index 5521 (追随趋势动量突破策略Momentum-Breakout-Strategy.md). Pine
    ``mom0 = close - close[length]``, ``mom1 = mom0 - mom0[1]``; sticky long when
    both positive and short when both negative. Fixed percent stops apply only while
    ``in_long_signal`` / ``in_short_signal`` from the latest momentum stance
    crossover timestamps. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-21: set stop from entry price, not ``positions_open`` after submit.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the position reduce-only and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. Besides the source stance-gated stop, the same side percent now also
    applies ungated from the actual average entry price; stop and one-sided signal exits
    latch (cancel open orders, keep closing) until actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    average-entry stop backup and exit latch.
    """

    def __init__(self, config: DualMomentumStanceStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= pct < 100:
                raise ValueError("stop loss percentages must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, bool] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        mom_len = int(config.momentum_length)
        self._closes: deque[float] = deque(maxlen=mom_len + 3)
        self._mom0_history: deque[float] = deque(maxlen=3)
        self._last_long_time = 0.0
        self._last_short_time = 0.0
        self._last_long_signal_time = 0.0
        self._last_short_signal_time = 0.0
        self._stop_price = 0.0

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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_long_signal = state is not None and state[2]
        in_short_signal = state is not None and state[3]
        if (is_long or is_short) and not self._exit_pending and self._stop_hit(
            high, low, is_long=is_long, in_long_signal=in_long_signal,
            in_short_signal=in_short_signal,
        ):
            self._stop_price = 0.0
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if state is None:
            return
        long_cond, short_cond, in_long_signal, in_short_signal = state
        if long_cond and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, in_long_signal)
                return
            self._open(OrderSide.BUY, close, in_long_signal)
        elif short_cond and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, in_short_signal)
                return
            self._open(OrderSide.SELL, close, in_short_signal)
        elif not self.config.allow_short and short_cond and is_long:
            self._stop_price = 0.0
            self._latch_exit(True)
        elif not self.config.allow_long and long_cond and is_short:
            self._stop_price = 0.0
            self._latch_exit(True)

    def _open(self, side: OrderSide, close: float, set_stop: bool) -> None:
        self._enter(side, close)
        if set_stop:
            if side == OrderSide.BUY:
                self._set_long_stop(close)
            else:
                self._set_short_stop(close)

    def _flip(self, side: OrderSide, close: float, set_stop: bool) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._stop_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        self._deferred_entry = (side, close, set_stop)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, set_stop = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, set_stop)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(
        self, high: float, low: float, *, is_long: bool, in_long_signal: bool,
        in_short_signal: bool,
    ) -> bool:
        """Source stance-gated stop, backed by the same percent from the actual entry."""
        if self._stop_price > 0.0:
            if is_long and in_long_signal and low <= self._stop_price:
                return True
            if not is_long and in_short_signal and high >= self._stop_price:
                return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if is_long:
            return low * 100.0 <= entry * (100.0 - float(self.config.long_stop_loss_pct))
        return high * 100.0 >= entry * (100.0 + float(self.config.short_stop_loss_pct))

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

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        mom_len = int(self.config.momentum_length)
        if len(self._closes) <= mom_len:
            return None
        closes = list(self._closes)
        mom0 = closes[-1] - closes[-1 - mom_len]
        prev_mom0 = self._mom0_history[-1] if self._mom0_history else None
        self._mom0_history.append(mom0)
        if prev_mom0 is None:
            return None
        mom1 = mom0 - prev_mom0
        long_cond = mom0 > 0.0 and mom1 > 0.0
        short_cond = mom0 < 0.0 and mom1 < 0.0
        bar_time = float(bar.ts_event)
        prev_long_time = self._last_long_time
        prev_short_time = self._last_short_time
        if long_cond:
            self._last_long_time = bar_time
        if short_cond:
            self._last_short_time = bar_time
        long_signal = crossed_over(prev_long_time, prev_short_time, self._last_long_time, self._last_short_time)
        short_signal = crossed_over(prev_short_time, prev_long_time, self._last_short_time, self._last_long_time)
        if long_signal:
            self._last_long_signal_time = bar_time
        if short_signal:
            self._last_short_signal_time = bar_time
        in_long_signal = self._last_long_signal_time > self._last_short_signal_time
        in_short_signal = self._last_short_signal_time > self._last_long_signal_time
        if not trade:
            return None
        return long_cond, short_cond, in_long_signal, in_short_signal

    def _set_long_stop(self, entry: float) -> None:
        self._stop_price = entry * (1.0 - float(self.config.long_stop_loss_pct) / 100.0)

    def _set_short_stop(self, entry: float) -> None:
        self._stop_price = entry * (1.0 + float(self.config.short_stop_loss_pct) / 100.0)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._mom0_history.clear()
        self._last_long_time = 0.0
        self._last_short_time = 0.0
        self._last_long_signal_time = 0.0
        self._last_short_signal_time = 0.0
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
