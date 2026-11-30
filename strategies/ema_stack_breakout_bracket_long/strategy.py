from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "ema-stack-breakout-bracket-long"


class EmaStackBreakoutBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 20
    mid_length: PositiveInt = 50
    slow_length: PositiveInt = 200
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStackBreakoutBracketLong(Strategy):
    """EMA stack breakout long with entry-fixed percent brackets.

    FMZ index 3756 (Multi-Timeframe-EMA-Cross-High-Win-Rate-Trend-Following-
    Strategy-Advanced.md). Long when ``crossover(close, ema20)`` with
    ``close > ema20 > ema50 > ema200``; ``strategy.exit`` at +10% / -5% from
    entry. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Long only.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The percent stop fixed at entry is the loss exit; a bracket
    breach closes reduce-only and latches (cancel open orders, keep closing) until actually
    flat with nothing pending. A position found without bracket state (restart) gets its
    brackets rebuilt from ``avg_px_open``; one without a strategy position record is closed
    through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    bracket rebuild.
    """

    def __init__(self, config: EmaStackBreakoutBracketLongConfig) -> None:
        super().__init__(config)
        if not (config.fast_length < config.mid_length < config.slow_length):
            raise ValueError("EMA lengths must be strictly increasing")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_length))
        self._mid = ExponentialMovingAverage(int(config.mid_length))
        self._slow = ExponentialMovingAverage(int(config.slow_length))
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self._exit_pending and not self._bracket_ready():
            # Restart or lost state: rebuild the brackets from the actual average entry.
            self._rebuild_brackets()
        exit_now = is_long and (not self._bracket_ready() or self._bracket_hit(high=high, low=low))

        buy_sig = self._advance(bar.close.as_double(), trade=True)
        if self._exit_pending or exit_now:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending() or not buy_sig or is_long or not self._is_flat():
            return

        close = bar.close.as_double()
        if self._enter(OrderSide.BUY, close):
            self._set_brackets(entry=close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _bracket_ready(self) -> bool:
        return self._stop_price > 0.0 and self._take_profit_price > 0.0

    def _rebuild_brackets(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if positions and float(positions[0].avg_px_open) > 0.0:
            self._set_brackets(entry=float(positions[0].avg_px_open))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, close: float, *, trade: bool) -> bool:
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        self._fast.update_raw(close)
        self._mid.update_raw(close)
        self._slow.update_raw(close)
        buy_sig = False
        if trade and self._fast.initialized and self._mid.initialized and self._slow.initialized:
            fast = float(self._fast.value)
            mid = float(self._mid.value)
            slow = float(self._slow.value)
            if prev_close is not None and prev_fast is not None:
                crossed = prev_close <= prev_fast and close > fast
                buy_sig = crossed and close > fast and fast > mid > slow
            self._prev_fast = fast
        elif self._fast.initialized:
            self._prev_fast = float(self._fast.value)
        self._prev_close = close
        return buy_sig

    def _set_brackets(self, *, entry: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._take_profit_price = entry * (1.0 + tp)
        self._stop_price = entry * (1.0 - sl)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._mid.reset()
        self._slow.reset()
        self._prev_close = None
        self._prev_fast = None
        self._clear_brackets()
        self._exit_pending = False
