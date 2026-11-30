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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


STRATEGY_SLUG = "ema20-200-rvi-random-bracket"


class Ema20200RviRandomBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 200
    rvi_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema20200RviRandomBracket(Strategy):
    """EMA 20/200 cross with RVI sign and per-bar random gate plus percent bracket.

    FMZ index 3270 (基于多指标集成和智能风控的量化交易系统-Multi-Indicator-Integration-and-Intelligent-Risk-Control-Quantitative-Trading-System.md).
    Long on ``crossover(ema20, ema200)`` with RVI > 0 and random gate == 1; short on
    crossunder with RVI < 0 and gate == -1. Bracket stop/limit from entry close.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Pine ``math.random()`` per bar is replaced by a deterministic bar-timestamp gate for
    reproducible backtests. Short bracket prices follow TradingView short semantics because
    the Pine source reuses the long stop/limit formulas for ``strategy.short``.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. An opposite signal closes reduce-only first
    and opens in ``on_position_closed`` only when flat with no pending orders. A
    bracket hit cancels open orders and closes reduce-only, latching until flat with
    nothing pending. After a restart a missing bracket is rebuilt from the position's
    ``avg_px_open``; a position without a strategy record or average price is
    latch-closed.

    Changelog 2026-08-14: EMA cross prev values advance on historical bars so warmup does
    not suppress the first post-warmup crossover.
    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip and
    bracket exit latch.
    """

    def __init__(self, config: Ema20200RviRandomBracketConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rvi_up_rma: float | None = None
        self._rvi_abs_rma: float | None = None
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and (
            self._stop_price <= 0.0 or self._take_profit_price <= 0.0
        ):
            self._restore_bracket(is_long)
        bracket_hit = in_position and self._bracket_hit(high, low, is_long=is_long)

        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or bracket_hit:
            if bracket_hit:
                self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        self._set_bracket(side, price)
        self._enter(side, price)

    def _set_bracket(self, side: OrderSide, price: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - sl)
            self._take_profit_price = price * (1.0 + tp)
        else:
            self._stop_price = price * (1.0 + sl)
            self._take_profit_price = price * (1.0 - tp)

    def _restore_bracket(self, is_long: bool) -> None:
        """Rebuild a bracket lost on restart from the cached average entry price.

        Same percent maths as ``_open``. Without this strategy's position record or a
        usable average price the exit latch is armed (reduce-only close, no entry).
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            self._stop_price = self._take_profit_price = 0.0
            self._exit_pending = True
            return
        self._set_bracket(OrderSide.BUY if is_long else OrderSide.SELL, avg)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        if prev_close is not None:
            delta = close - prev_close
            period = int(self.config.rvi_length)
            self._rvi_up_rma = _rma_step(self._rvi_up_rma, delta, period)
            self._rvi_abs_rma = _rma_step(self._rvi_abs_rma, abs(delta), period)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if self._fast.initialized and self._slow.initialized:
            prev_fast = self._prev_fast
            prev_slow = self._prev_slow
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            if trade and prev_fast is not None and prev_slow is not None:
                rvi = 0.0
                if self._rvi_up_rma is not None and self._rvi_abs_rma and self._rvi_abs_rma != 0.0:
                    rvi = self._rvi_up_rma / self._rvi_abs_rma
                gate = 1 if (bar.ts_event % 2) == 0 else -1
                cross_up = prev_fast <= prev_slow and fast_val > slow_val
                cross_dn = prev_fast >= prev_slow and fast_val < slow_val
                long_sig = cross_up and rvi > 0.0 and gate == 1
                short_sig = cross_dn and rvi < 0.0 and gate == -1
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        self._prev_close = close
        return long_sig, short_sig

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if is_long:
            stop_hit = self._stop_price > 0.0 and low <= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            return stop_hit or tp_hit
        stop_hit = self._stop_price > 0.0 and high >= self._stop_price
        tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return stop_hit or tp_hit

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._rvi_up_rma = None
        self._rvi_abs_rma = None
        self._prev_close = None
        self._prev_fast = None
        self._prev_slow = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
