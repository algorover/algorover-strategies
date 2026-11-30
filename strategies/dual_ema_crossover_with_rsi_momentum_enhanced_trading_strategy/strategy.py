from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def source_signals(
    *,
    previous_fast_ema: float | None,
    previous_slow_ema: float | None,
    fast_ema: float,
    slow_ema: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> tuple[bool, bool]:
    """Return the Pine long and short decisions for one completed bar."""
    if previous_fast_ema is None or previous_slow_ema is None:
        return False, False
    crossed_above = fast_ema > slow_ema and previous_fast_ema <= previous_slow_ema
    crossed_below = fast_ema < slow_ema and previous_fast_ema >= previous_slow_ema
    return (
        crossed_above and rsi < rsi_overbought,
        crossed_below and rsi > rsi_oversold,
    )


def exit_levels(
    *,
    side: OrderSide,
    close: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[float, float]:
    """Return the fixed stop and limit prices created on the signal bar."""
    stop_fraction = stop_loss_percent / 100.0
    profit_fraction = take_profit_percent / 100.0
    if side == OrderSide.BUY:
        return close * (1.0 - stop_fraction), close * (1.0 + profit_fraction)
    return close * (1.0 + stop_fraction), close * (1.0 - profit_fraction)


def bracket_exit_reason(
    *,
    side: OrderSide,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    stop_price: float,
    take_profit_price: float,
) -> str | None:
    """Return the first bracket leg reached under Pine's inferred bar path."""
    if side == OrderSide.BUY:
        stop_reached = bar_low <= stop_price
        profit_reached = bar_high >= take_profit_price
    else:
        stop_reached = bar_high >= stop_price
        profit_reached = bar_low <= take_profit_price
    if not stop_reached and not profit_reached:
        return None
    if stop_reached and not profit_reached:
        return "STOP_EXIT"
    if profit_reached and not stop_reached:
        return "TAKE_PROFIT_EXIT"

    visits_high_first = abs(bar_open - bar_high) < abs(bar_open - bar_low)
    if side == OrderSide.BUY:
        return "TAKE_PROFIT_EXIT" if visits_high_first else "STOP_EXIT"
    return "STOP_EXIT" if visits_high_first else "TAKE_PROFIT_EXIT"


class _SmaSeededEma:
    """Incrementally calculate a Pine-compatible SMA-seeded EMA."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _WilderAverage:
    """Incrementally calculate Pine's RMA with an arithmetic seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1.0) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineRsi:
    """Calculate Pine RSI from Wilder averages of close changes."""

    def __init__(self, period: int) -> None:
        self._gains = _WilderAverage(period)
        self._losses = _WilderAverage(period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        average_gain = self._gains.update(max(change, 0.0))
        average_loss = self._losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            self.value = 100.0
        elif average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = average_gain / average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._previous_close = None
        self.value = None


STRATEGY_SLUG = "dual-ema-crossover-with-rsi-momentum-enhanced-trading-strategy"


class DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    """Configuration preserving every representable FMZ source input.

    The source ``position_size_percent`` (percent of compounding equity) is replaced by
    managed ``order_fraction`` sizing.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    ema_short: PositiveInt = 9
    ema_long: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stop_loss_percent: PositiveFloat = 1.0
    take_profit_percent: PositiveFloat = 2.0
    warmup_days: PositiveInt = 42
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategy(Strategy):
    """Bar-close implementation of FMZ strategy 473706.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. An opposite signal closes the open position
    reduce-only first and defers the new entry (with its signal-close bracket) until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    fixed stop/take-profit bracket (from the signal close, activated on entry fill) is
    evaluated on completed bars; a trigger cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replaces
    position_size_percent), close-then-open reversal, reduce-only bracket exits and
    exit latch.
    """

    def __init__(
        self,
        config: DualEmaCrossoverWithRsiMomentumEnhancedTradingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.ema_short >= config.ema_long:
            raise ValueError("ema_short must be below ema_long")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.fast_ema = _SmaSeededEma(config.ema_short)
        self.slow_ema = _SmaSeededEma(config.ema_long)
        self.rsi = _PineRsi(config.rsi_length)
        self.active_stop: float | None = None
        self.active_take_profit: float | None = None
        self._pending_brackets: dict = {}
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, tuple[float, float]] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        prior_fast = self.fast_ema.value
        prior_slow = self.slow_ema.value
        self._update_indicators(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._active_exit_reason(bar, is_long=is_long) is not None
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not self._indicators_ready() or self._has_pending():
            return

        assert self.fast_ema.value is not None
        assert self.slow_ema.value is not None
        assert self.rsi.value is not None
        long_signal, short_signal = source_signals(
            previous_fast_ema=prior_fast,
            previous_slow_ema=prior_slow,
            fast_ema=self.fast_ema.value,
            slow_ema=self.slow_ema.value,
            rsi=self.rsi.value,
            rsi_overbought=self.config.rsi_overbought,
            rsi_oversold=self.config.rsi_oversold,
        )
        if long_signal == short_signal:
            return
        side = OrderSide.BUY if long_signal else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        bracket = exit_levels(
            side=side,
            close=close,
            stop_loss_percent=self.config.stop_loss_percent,
            take_profit_percent=self.config.take_profit_percent,
        )
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, bracket)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, bracket)

    def _update_indicators(self, bar: Bar) -> None:
        """Update all source indicators from one completed bar."""
        close = bar.close.as_double()
        self.fast_ema.update(close)
        self.slow_ema.update(close)
        self.rsi.update(close)

    def _indicators_ready(self) -> bool:
        return all(
            value is not None
            for value in (self.fast_ema.value, self.slow_ema.value, self.rsi.value)
        )

    def _active_exit_reason(self, bar: Bar, *, is_long: bool) -> str | None:
        """Evaluate the fixed bracket established by the latest filled entry."""
        if self.active_stop is None or self.active_take_profit is None:
            # Position without an active source bracket: exit rather than hold unprotected.
            return "UNPROTECTED_EXIT"
        return bracket_exit_reason(
            side=OrderSide.BUY if is_long else OrderSide.SELL,
            bar_open=bar.open.as_double(),
            bar_high=bar.high.as_double(),
            bar_low=bar.low.as_double(),
            stop_price=self.active_stop,
            take_profit_price=self.active_take_profit,
        )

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
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float, bracket: tuple[float, float]) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tags=["LONG" if side == OrderSide.BUY else "SHORT"],
        )
        self._pending_brackets[order.client_order_id] = bracket
        self.submit_order(order)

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

    def on_order_filled(self, event) -> None:
        """Activate the source bracket of the entry order that filled."""
        bracket = self._pending_brackets.get(event.client_order_id)
        if bracket is not None:
            self.active_stop, self.active_take_profit = bracket

    def on_order_rejected(self, event) -> None:
        self._pending_brackets.pop(event.client_order_id, None)

    def on_order_canceled(self, event) -> None:
        self._pending_brackets.pop(event.client_order_id, None)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.active_stop = None
        self.active_take_profit = None
        self._pending_brackets.clear()
        if self._deferred_entry is None:
            return
        side, price, bracket = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, bracket)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.rsi.reset()
        self.active_stop = None
        self.active_take_profit = None
        self._pending_brackets.clear()
        self._exit_pending = False
        self._deferred_entry = None
