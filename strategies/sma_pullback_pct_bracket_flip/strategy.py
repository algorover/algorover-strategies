from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-pullback-pct-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class SmaPullbackPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 25
    trend_ema_length: PositiveInt = 150
    retracement_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.25
    break_even_trigger_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaPullbackPctBracketFlip(Strategy):
    """SMA cross pullback long with immediate filtered short and percent exits.

    FMZ index 5379 (Trend-Retracement-Dynamic-Entry-Strategy-with-Adjustable-Risk-Management.md).
    Long waits for a fixed-percent pullback after SMA10/25 bullish cross; short enters on
    bearish cross when close is below EMA150. Pine point TP/SL/BE defaults converted to
    percent-of-entry (1000/250/500 points → 1.0/0.25/0.5 pct). Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. Source TP/SL/BE exits close reduce-only through a persistent latch
    (cancel open orders, keep closing until flat with nothing pending). After a restart an
    open position without entry state rebuilds its levels from the actual average entry
    price; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit
    latch and restart stop rebuild.
    """

    def __init__(self, config: SmaPullbackPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_fast = SimpleMovingAverage(int(config.fast_length))
        self._sma_slow = SimpleMovingAverage(int(config.slow_length))
        self._ema_trend = ExponentialMovingAverage(int(config.trend_ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_close: float | None = None
        self._long_signal_active = False
        self._pull_high: float | None = None
        self._retrace_level: float | None = None
        self._be_long = False
        self._be_short = False
        self._entry_price = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        close = bar.close.as_double()
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        long_entry, short_entry = signals

        if in_position and self._entry_price <= 0.0 and not self._restore_entry():
            # Position without entry state or strategy record: exit rather than hold unprotected.
            self._latch_exit(True)
            return
        if (is_long and self._manage_long_exits(close)) or (
            is_short and self._manage_short_exits(close)
        ):
            self._latch_exit(True)
            return
        if not in_position:
            self._be_long = False
            self._be_short = False
            self._entry_price = 0.0
            if not self._long_signal_active:
                self._pull_high = None
                self._retrace_level = None

        if self._has_pending():
            return

        if long_entry and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._entry_price = price
            self._be_long = False
            self._be_short = False

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._entry_price = 0.0
        self._open(side, price)

    def _restore_entry(self) -> bool:
        """Rebuild TP/SL/BE levels from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        self._be_long = False
        self._be_short = False
        return True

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
        self._entry_price = 0.0
        self._be_long = False
        self._be_short = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _manage_long_exits(self, close: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        fast = float(self._sma_fast.value)
        slow = float(self._sma_slow.value)
        ema = float(self._ema_trend.value)
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        if (
            prev_fast is not None
            and prev_slow is not None
            and _crossed_under(prev_fast, prev_slow, fast, slow)
            and close < ema
        ):
            return True
        be_trigger = float(self.config.break_even_trigger_pct) / 100.0
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        tp_frac = float(self.config.take_profit_pct) / 100.0
        entry = self._entry_price
        if close >= entry * (1.0 + be_trigger):
            self._be_long = True
        stop = entry if self._be_long else entry * (1.0 - sl_frac)
        return close <= stop or close >= entry * (1.0 + tp_frac)

    def _manage_short_exits(self, close: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        be_trigger = float(self.config.break_even_trigger_pct) / 100.0
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        tp_frac = float(self.config.take_profit_pct) / 100.0
        entry = self._entry_price
        if close <= entry * (1.0 - be_trigger):
            self._be_short = True
        stop = entry if self._be_short else entry * (1.0 + sl_frac)
        return close >= stop or close <= entry * (1.0 - tp_frac)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow

        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        self._ema_trend.update_raw(close)
        if not all(x.initialized for x in (self._sma_fast, self._sma_slow, self._ema_trend)):
            self._prev_close = close
            return None

        fast = float(self._sma_fast.value)
        slow = float(self._sma_slow.value)
        ema = float(self._ema_trend.value)
        long_cross = (
            prev_fast is not None
            and prev_slow is not None
            and _crossed_over(prev_fast, prev_slow, fast, slow)
        )
        short_cross = (
            prev_fast is not None
            and prev_slow is not None
            and _crossed_under(prev_fast, prev_slow, fast, slow)
        )
        short_valid = close < ema

        long_entry = short_entry = False
        if not trade:
            if long_cross:
                self._long_signal_active = True
                self._pull_high = high
            if self._long_signal_active:
                self._pull_high = max(self._pull_high or high, high)
                retrace_frac = float(self.config.retracement_pct) / 100.0
                self._retrace_level = self._pull_high * (1.0 - retrace_frac)
        else:
            flat = not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(
                self.config.instrument_id
            )
            if flat:
                if long_cross:
                    self._long_signal_active = True
                    self._pull_high = high
                if self._long_signal_active:
                    self._pull_high = max(self._pull_high or high, high)
                    retrace_frac = float(self.config.retracement_pct) / 100.0
                    self._retrace_level = self._pull_high * (1.0 - retrace_frac)
                    if (
                        prev_close is not None
                        and self._retrace_level is not None
                        and _crossed_over(prev_close, self._retrace_level, close, self._retrace_level)
                    ):
                        long_entry = True
                        self._long_signal_active = False
                if short_cross and short_valid:
                    short_entry = True

        self._prev_fast = fast
        self._prev_slow = slow
        self._prev_close = close
        if not trade:
            return False, False
        return long_entry, short_entry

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._ema_trend.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_close = None
        self._long_signal_active = False
        self._pull_high = None
        self._retrace_level = None
        self._be_long = False
        self._be_short = False
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
