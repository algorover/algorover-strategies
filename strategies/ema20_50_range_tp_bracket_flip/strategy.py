from __future__ import annotations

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


STRATEGY_SLUG = "ema20-50-range-tp-bracket-flip"


class Ema20_50RangeTpBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 50
    tp1_multiplier: PositiveFloat = 0.5
    tp2_multiplier: PositiveFloat = 1.0
    tp3_multiplier: PositiveFloat = 1.5
    tp4_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema20_50RangeTpBracketFlip(Strategy):
    """EMA20/50 crossover flip with prior-range take-profit brackets.

    FMZ index 3878 (多层级多周期指数均线交叉动态盈利优化策略-Multi-Level-Multi-Period-EMA-Crossover-Dynamic-Take-Profit-Optimization-Strategy.md).
    Executable Pine: ``crossover(ema20, ema50)`` long / ``crossunder`` short; four TP
    limits from prior bar range multipliers; 3% stop refreshed from close each bar.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. First touched TP level closes.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite cross closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The close-refreshed stop is re-anchored every bar and is not a loss
    exit, so V3 also applies ``stop_loss_pct`` from the actual average entry price. Any
    bracket or loss-exit breach, or a position without known brackets or strategy position
    record, closes reduce-only and latches (cancel open orders, keep closing) until actually
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    average-entry stop and exit latch.
    """

    def __init__(self, config: Ema20_50RangeTpBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._take_profits: list[float] = []
        self._stop_price = 0.0
        self._is_long_bracket = False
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = False
        if in_position:
            self._refresh_stop(close)
            exit_hit = self._bracket_hit(long=is_long, high=high, low=low) or self._stop_hit(
                high, low, is_long=is_long,
            )

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            self._clear_brackets()
            is_long = is_short = in_position = False
        if long_sig == short_sig or self._has_pending():
            return
        side = OrderSide.BUY if long_sig else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        self._set_brackets(long=side == OrderSide.BUY, signal_high=high, signal_low=low, close=close)
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Added loss exit: ``stop_loss_pct`` from the actual average entry price."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)

        long_sig = short_sig = False
        if trade and self._ema_fast.initialized and self._ema_slow.initialized:
            if prev_fast is not None and prev_slow is not None:
                fast_val = float(self._ema_fast.value)
                slow_val = float(self._ema_slow.value)
                if prev_fast <= prev_slow and fast_val > slow_val:
                    long_sig = True
                if prev_fast >= prev_slow and fast_val < slow_val:
                    short_sig = True

        if self._ema_fast.initialized and self._ema_slow.initialized:
            self._prev_fast = float(self._ema_fast.value)
            self._prev_slow = float(self._ema_slow.value)
        return long_sig, short_sig

    def _set_brackets(
        self,
        *,
        long: bool,
        signal_high: float,
        signal_low: float,
        close: float,
    ) -> None:
        rng = signal_high - signal_low
        mults = [
            float(self.config.tp1_multiplier),
            float(self.config.tp2_multiplier),
            float(self.config.tp3_multiplier),
            float(self.config.tp4_multiplier),
        ]
        if long:
            self._take_profits = [signal_high + rng * m for m in mults]
            self._stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            self._is_long_bracket = True
        else:
            self._take_profits = [signal_low - rng * m for m in mults]
            self._stop_price = close * (1.0 + float(self.config.stop_loss_pct) / 100.0)
            self._is_long_bracket = False

    def _refresh_stop(self, close: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        if self._is_long_bracket:
            self._stop_price = close * (1.0 - sl)
        else:
            self._stop_price = close * (1.0 + sl)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or not self._take_profits:
            # Position without known brackets (restart/external): exit rather than hold.
            return True
        if long:
            if low <= self._stop_price:
                return True
            return any(high >= tp for tp in self._take_profits)
        if high >= self._stop_price:
            return True
        return any(low <= tp for tp in self._take_profits)

    def _clear_brackets(self) -> None:
        self._take_profits = []
        self._stop_price = 0.0
        self._is_long_bracket = False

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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
