from __future__ import annotations

from datetime import UTC
from datetime import datetime
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-rr-daily-limits-convergence"


Signal = Literal["LONG", "SHORT"]


def macd_convergence_signal(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    threshold: float,
) -> Signal | None:
    """Return a direction only when the MACD lines cross beyond the source threshold."""
    if previous_macd <= previous_signal and macd > signal and macd > threshold:
        return "LONG"
    if previous_macd >= previous_signal and macd < signal and macd < -threshold:
        return "SHORT"
    return None


def next_trailing_stop(
    side: int,
    close: float,
    entry_price: float,
    current_stop: float | None,
    activation_distance: float,
) -> float | None:
    """Return the Pine-compatible persistent trailing stop after a bar closes."""
    if side > 0 and close - entry_price > activation_distance:
        return close - activation_distance
    if side < 0 and entry_price - close > activation_distance:
        return close + activation_distance
    return current_stop


def trailing_stop_triggered(side: int, close: float, trailing_stop: float | None) -> bool:
    """Return whether the close crossed the active trailing stop."""
    if trailing_stop is None:
        return False
    if side > 0:
        return close < trailing_stop
    return close > trailing_stop


def daily_limit_triggered(current_daily_pl: float, max_loss: float, max_profit: float) -> bool:
    """Return whether the current marked PnL reached either daily equity limit."""
    return current_daily_pl <= -max_loss or current_daily_pl >= max_profit


def fixed_exit_prices(
    side: int,
    high: float,
    low: float,
    minimum_tick: float,
    take_profit_distance: float,
    stop_loss_distance: float,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices using the source price expressions."""
    if side > 0:
        return high + take_profit_distance / minimum_tick, low - stop_loss_distance / minimum_tick
    return low - take_profit_distance / minimum_tick, high + stop_loss_distance / minimum_tick


def fixed_exit_triggered(
    side: int,
    high: float,
    low: float,
    take_profit_price: float | None,
    stop_loss_price: float | None,
) -> bool:
    """Return whether an active source-defined fixed exit was touched within a bar."""
    if take_profit_price is None or stop_loss_price is None:
        return False
    if side > 0:
        return high >= take_profit_price or low <= stop_loss_price
    return low <= take_profit_price or high >= stop_loss_price


class _Macd:
    """Compute the standard close-based MACD using verified EMA call sites."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal_average = ExponentialMovingAverage(signal_period)
        self.macd = 0.0
        self.signal = 0.0
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None

    @property
    def initialized(self) -> bool:
        return self.previous_macd is not None and self.previous_signal is not None

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return

        next_macd = self.fast.value - self.slow.value
        self.signal_average.update_raw(next_macd)
        if not self.signal_average.initialized:
            return

        next_signal = self.signal_average.value
        if self.previous_macd is None:
            self.previous_macd = next_macd
            self.previous_signal = next_signal
        else:
            self.previous_macd = self.macd
            self.previous_signal = self.signal
        self.macd = next_macd
        self.signal = next_signal

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal_average.reset()
        self.macd = 0.0
        self.signal = 0.0
        self.previous_macd = None
        self.previous_signal = None


class MacdRrDailyLimitsConvergenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric defaults from FMZ 453278."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 9
    macd_threshold: PositiveFloat = 1.5
    take_profit_distance: PositiveFloat = 600.0
    stop_loss_distance: PositiveFloat = 100.0
    trailing_distance: PositiveFloat = 300.0
    max_daily_loss: PositiveFloat = 600.0
    max_daily_profit: PositiveFloat = 1800.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.34e-05


class MacdRrDailyLimitsConvergence(Strategy):
    """Run the daily MACD convergence and risk lifecycle from FMZ strategy 453278.

    Managed runtime contract: one position; openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replaces the source
    fixed quantity of 1 contract and its enlarged netting reversal order). A reversal
    closes reduce-only first and the new side opens only in ``on_position_closed`` once
    actually flat with nothing pending. The source fixed, trailing and daily-limit exits
    are kept; because their absolute point/currency distances are inert at the preset
    notional, a ``stop_loss_pct`` stop from the actual average fill is checked on
    completed bars (restart-safe: read from the cached position). A net position without
    a strategy position record is closed. Every exit latches: cancel open orders, keep
    closing reduce-only until actually flat with nothing pending; no entry meanwhile.
    Exits are evaluated before new signals on each bar.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-first reversal,
    actual-fill stop and exit latch.
    """

    def __init__(self, config: MacdRrDailyLimitsConvergenceConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast period must be less than the slow period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        for value in (config.stop_loss_distance, config.trailing_distance, config.max_daily_loss):
            if value < 0.0001:
                raise ValueError("stop distances and max_daily_loss must be >= 0.0001")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.indicator = _Macd(
            int(config.fast_period),
            int(config.slow_period),
            int(config.signal_period),
        )
        self.trailing_stop_price: float | None = None
        self.take_profit_price: float | None = None
        self.stop_loss_price: float | None = None
        self.realized_pnl = 0.0
        self.day_key: str | None = None
        self.start_of_day_equity = 0.0
        self._entry_anchor: tuple[float, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = in_position and not self._exit_pending and (
            self._stop_hit(high, low, is_long=is_long)
            or (not self._has_pending() and self._risk_exit(bar, close))
        )
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return

        side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        self._entry_anchor = (high, low)
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> Signal | None:
        close = bar.close.as_double()
        self.indicator.update_raw(close)
        if not trade:
            return None
        self._refresh_daily_baseline(bar, close)
        if not self.indicator.initialized:
            return None
        assert self.indicator.previous_macd is not None
        assert self.indicator.previous_signal is not None
        return macd_convergence_signal(
            self.indicator.previous_macd,
            self.indicator.previous_signal,
            self.indicator.macd,
            self.indicator.signal,
            float(self.config.macd_threshold),
        )

    def on_position_closed(self, event) -> None:
        """Accumulate realized PnL and open a deferred reversal once actually flat."""
        if event.instrument_id != self.config.instrument_id:
            return
        realized = getattr(event, "realized_pnl", None)
        if realized is not None:
            self.realized_pnl += realized.as_double()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _open_position(self):
        """Return the current strategy position, or None while flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit the effective bar-close entry and retain its source fixed exits."""
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        high, low = self._entry_anchor or (price, price)
        numeric_side = 1 if side == OrderSide.BUY else -1
        self.take_profit_price, self.stop_loss_price = fixed_exit_prices(
            numeric_side,
            high,
            low,
            self.instrument.price_increment.as_double(),
            float(self.config.take_profit_distance),
            float(self.config.stop_loss_distance),
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _risk_exit(self, bar: Bar, close: float) -> bool:
        """Return whether a source fixed, trailing or daily-limit exit fired this bar."""
        position = self._open_position()
        if position is None:
            return False
        side = 1 if position.is_long else -1
        if fixed_exit_triggered(
            side,
            bar.high.as_double(),
            bar.low.as_double(),
            self.take_profit_price,
            self.stop_loss_price,
        ):
            return True
        self.trailing_stop_price = next_trailing_stop(
            side,
            close,
            position.avg_px_open,
            self.trailing_stop_price,
            float(self.config.trailing_distance),
        )
        if trailing_stop_triggered(side, close, self.trailing_stop_price):
            return True
        current_daily_pl = self._marked_equity(close) - self.start_of_day_equity
        return daily_limit_triggered(
            current_daily_pl,
            float(self.config.max_daily_loss),
            float(self.config.max_daily_profit),
        )

    def _marked_equity(self, close: float) -> float:
        position = self._open_position()
        if position is None:
            return self.realized_pnl
        side = 1.0 if position.is_long else -1.0
        unrealized = side * (close - position.avg_px_open) * position.quantity.as_double()
        return self.realized_pnl + unrealized

    def _refresh_daily_baseline(self, bar: Bar, close: float) -> None:
        day_key = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC).date().isoformat()
        if day_key != self.day_key:
            self.day_key = day_key
            self.start_of_day_equity = self._marked_equity(close)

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
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self.trailing_stop_price = None
        self.take_profit_price = None
        self.stop_loss_price = None
        self.realized_pnl = 0.0
        self.day_key = None
        self.start_of_day_equity = 0.0
        self._entry_anchor = None
        self._exit_pending = False
        self._deferred_entry = None
