from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-200-10-filter-long"


class Ema20010FilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_ema_length: PositiveInt = 200
    fast_ema_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 0.10
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema20010FilterLong(Strategy):
    """Long-only EMA(200) trend filter with EMA(10) exit and percent stop.

    FMZ index 3148 (The-EMA-Cross-Quantitative-Strategy.md). Executable Pine enters long
    when ``close > ma1(200)`` flat; exits when ``close < ma2(10)`` or when
    ``(buyPrice - close) / close > stop_loss_pct`` (a fraction, e.g. 0.10). Pine sets
    ``buyPrice`` to the open after the entry signal; this port uses the actual average
    entry price. Time filter inputs are wide open and omitted. ``i_lowerClose`` is false
    in source. Bar TF: source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A stop breach closes reduce-only, then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop anchored on the actual
    average entry price, positive stop bound and exit latch.
    """

    def __init__(self, config: Ema20010FilterLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_pct < 0.001:
            raise ValueError("stop_loss_pct must be at least 0.001")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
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

    def _signals(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        buy_sig, _slow_val, fast_val = self._advance(close, trade=True)
        return buy_sig, close < fast_val

    def _stop_hit(self, bar: Bar) -> bool:
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        close = bar.close.as_double()
        # Source: (buyPrice - close) / close > stop_loss_pct, multiplied out.
        return entry - close > close * float(self.config.stop_loss_pct)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        enter_long, close_long = self._signals(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar)
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not is_long and self._is_flat():
            self._enter(OrderSide.BUY, bar.close.as_double())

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

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, float, float]:
        self._slow.update_raw(close)
        self._fast.update_raw(close)
        buy_sig = False
        slow_val = fast_val = 0.0
        if self._slow.initialized and self._fast.initialized:
            slow_val = float(self._slow.value)
            fast_val = float(self._fast.value)
            buy_sig = close > slow_val
            if trade:
                flat = not self.portfolio.is_net_long(self.config.instrument_id)
                buy_sig = buy_sig and flat
        return buy_sig, slow_val, fast_val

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
        self._slow.reset()
        self._fast.reset()
        self._exit_pending = False
