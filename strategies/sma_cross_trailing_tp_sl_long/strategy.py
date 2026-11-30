from __future__ import annotations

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


STRATEGY_SLUG = "sma-cross-trailing-tp-sl-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class SmaCrossTrailingTpSlLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 21
    slow_ma_length: PositiveInt = 49
    take_profit_pct: PositiveFloat = 0.12
    take_profit_qty_pct: PositiveFloat = 0.50
    enable_trailing_take_profit: bool = True
    trailing_take_profit_deviation_pct: PositiveFloat = 0.01
    trailing_stop_loss_pct: PositiveFloat = 0.075
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossTrailingTpSlLong(Strategy):
    """SMA golden cross long with partial TP and trailing stop loss.

    FMZ index 5420 (趋势跟踪止盈追踪止损策略Trailing-Take-Profit-Trailing-Stop-Loss-Strategy.md).
    Executable Pine: long on ``crossover(fastMA, slowMA)``; partial take profit at 12% (50% qty);
    optional trailing take profit with 1% deviation; trailing stop 7.5% ratcheting from entry then
    from highs after TP reached. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    2026-08-21: pending-order gate blocks entries only, not in-position TP/SL management.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source trailing stop remains the loss exit; when its state is missing (for example
    after a restart) it is rebuilt from the actual average entry and position size. A stop
    hit, an unexpected short, or a position without a strategy record cancels orders and
    latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SmaCrossTrailingTpSlLongConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.001 <= config.trailing_stop_loss_pct <= 0.99:
            raise ValueError("trailing_stop_loss_pct must be between 0.001 and 0.99")
        if config.take_profit_qty_pct > 1.0:
            raise ValueError("take_profit_qty_pct must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = SimpleMovingAverage(int(config.fast_ma_length))
        self._slow = SimpleMovingAverage(int(config.slow_ma_length))
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._entry_avg = 0.0
        self._entry_qty = 0.0
        self._partial_done = False
        self._trail_started = False
        self._trail_stop = 0.0
        self._trail_tp_peak = 0.0
        self._trail_tp_active = False
        self._prev_high = 0.0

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
            self._update_mas(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev_fast, prev_slow = self._update_mas(bar.close.as_double())
        if not self._fast.initialized or not self._slow.initialized:
            self._prev_high = bar.high.as_double()
            return

        iid = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        # In-position management (trailing stop, partial take profit) ignores pending orders.
        stop_hit = in_position and self._stop_hit(high=high, low=low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._prev_high = high
                return
            is_long = False

        if self._has_pending():
            self._prev_high = high
            return

        crossed_up = _crossed_over(prev_fast, prev_slow, self._fast.value, self._slow.value)
        if crossed_up and not is_long:
            self._enter_long(close)
        self._prev_high = high

    def _stop_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        """Source trailing stop; its state is rebuilt from the actual fill when missing."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        if self._entry_avg <= 0.0:
            # Restart or unknown position: rebuild from avg_px_open and the position size.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._reset_trade_state()
            self._entry_avg = entry
            self._entry_qty = abs(float(positions[0].quantity))
        return self._manage_long(high=high, low=low)

    def _update_mas(self, close: float) -> tuple[float, float]:
        prev = (self._prev_fast, self._prev_slow)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._prev_fast = self._fast.value
        self._prev_slow = self._slow.value
        return prev

    def _manage_long(self, *, high: float, low: float) -> bool:
        tp_price = self._entry_avg * (1.0 + float(self.config.take_profit_pct))
        if high >= tp_price or self._prev_high >= tp_price:
            self._trail_started = True
        stop_val = (
            high * (1.0 - float(self.config.trailing_stop_loss_pct))
            if self._trail_started
            else self._entry_avg * (1.0 - float(self.config.trailing_stop_loss_pct))
        )
        self._trail_stop = max(self._trail_stop, stop_val) if self._trail_stop > 0.0 else stop_val
        if low <= self._trail_stop:
            # The caller cancels orders and latches reduce-only closes until flat.
            self._reset_trade_state()
            return True

        if not self._partial_done and high >= tp_price:
            if self.config.enable_trailing_take_profit:
                self._trail_tp_active = True
                self._trail_tp_peak = max(self._trail_tp_peak, high)
                dev = float(self.config.trailing_take_profit_deviation_pct)
                if low <= self._trail_tp_peak * (1.0 - dev):
                    self._partial_close(float(self.config.take_profit_qty_pct))
                    self._partial_done = True
                    self._trail_tp_active = False
            else:
                self._partial_close(float(self.config.take_profit_qty_pct))
                self._partial_done = True
        elif self._trail_tp_active and not self._partial_done:
            self._trail_tp_peak = max(self._trail_tp_peak, high)
            dev = float(self.config.trailing_take_profit_deviation_pct)
            if low <= self._trail_tp_peak * (1.0 - dev):
                self._partial_close(float(self.config.take_profit_qty_pct))
                self._partial_done = True
                self._trail_tp_active = False
        return False

    def _partial_close(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        qty = self._entry_qty * fraction
        partial = self.instrument.make_qty(qty, round_down=True)
        if partial.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=partial,
                reduce_only=True,
            ),
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_avg = price
        self._entry_qty = quantity.as_double()
        self._partial_done = False
        self._trail_started = False
        self._trail_stop = 0.0
        self._trail_tp_peak = 0.0
        self._trail_tp_active = False

    def _reset_trade_state(self) -> None:
        self._entry_avg = 0.0
        self._entry_qty = 0.0
        self._partial_done = False
        self._trail_started = False
        self._trail_stop = 0.0
        self._trail_tp_peak = 0.0
        self._trail_tp_active = False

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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._reset_trade_state()
        self._prev_high = 0.0
        self._exit_pending = False
        self._deferred_entry = None
