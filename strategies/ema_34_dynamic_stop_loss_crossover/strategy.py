from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-34-dynamic-stop-loss-crossover"


@dataclass(frozen=True)
class TradeLevels:
    """Price levels derived from the signal close and the previous bar low."""

    entry_price: float
    initial_stop: float
    risk: float
    take_profit: float


def crossed_above_ema(
    *,
    previous_close: float,
    previous_ema: float,
    close: float,
    ema: float,
) -> bool:
    """Return whether close crossed strictly above the EMA on this closed bar."""
    return close > ema and previous_close <= previous_ema


def make_trade_levels(
    *,
    entry_price: float,
    previous_low: float,
    take_profit_rr: float,
) -> TradeLevels:
    """Return source-equivalent entry, risk, stop, and profit levels."""
    risk = entry_price - previous_low
    return TradeLevels(
        entry_price=entry_price,
        initial_stop=previous_low,
        risk=risk,
        take_profit=entry_price + risk * take_profit_rr,
    )


def updated_stop_loss(
    *,
    close: float,
    entry_price: float,
    risk: float,
    current_stop: float,
    break_even_rr: float,
) -> float:
    """Move the stop to entry after the closed-bar break-even threshold is reached."""
    if close >= entry_price + risk * break_even_rr:
        return entry_price
    return current_stop


def exit_reason(*, low: float, high: float, stop_loss: float, take_profit: float) -> str | None:
    """Return the first source-ordered exit condition met by the closed bar."""
    if low <= stop_loss:
        return "STOP_LOSS"
    if high >= take_profit:
        return "TAKE_PROFIT"
    return None


class Ema34DynamicStopLossCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 489638 one-hour EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 34
    break_even_rr: PositiveFloat = 3.0
    take_profit_rr: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Ema34DynamicStopLossCrossover(Strategy):
    """Trade the FMZ 489638 long-only EMA crossover on closed one-hour bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (order_fraction 1.0 of initial_capital replaces the source
    full-balance allocation). The source previous-bar-low stop, break-even move and
    take-profit are kept; a hit cancels open orders and latches reduce-only closing until
    flat with nothing pending. A long position without trade state is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: Ema34DynamicStopLossCrossoverConfig) -> None:
        super().__init__(config)
        if config.break_even_rr < 0.1:
            raise ValueError("The break-even ratio must be at least 0.1")
        if config.break_even_rr >= config.take_profit_rr:
            raise ValueError("The break-even ratio must be less than the take-profit ratio")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self._previous_close: float | None = None
        self._previous_low: float | None = None
        self._previous_ema: float | None = None
        self._in_trade = False
        self._entry_price: float | None = None
        self._risk: float | None = None
        self._stop_loss: float | None = None
        self._take_profit: float | None = None
        self._exit_pending = False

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
            self._update_bar_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        previous_close = self._previous_close
        previous_low = self._previous_low
        previous_ema = self._previous_ema
        self.ema.update_raw(close)
        current_ema = self.ema.value
        self._previous_close = close
        self._previous_low = low
        self._previous_ema = current_ema

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and not self._in_trade):
            # Latched exit, or a long without trade state: close before any new entry.
            self._clear_trade_state()
            if self._latch_exit(is_long):
                return

        if (
            self.ema.initialized
            and previous_close is not None
            and previous_low is not None
            and previous_ema is not None
            and not self._in_trade
            and not is_long
            and not self._has_pending_orders()
            and crossed_above_ema(
                previous_close=previous_close,
                previous_ema=previous_ema,
                close=close,
                ema=current_ema,
            )
        ):
            levels = make_trade_levels(
                entry_price=close,
                previous_low=previous_low,
                take_profit_rr=self.config.take_profit_rr,
            )
            if self._enter_long(close):
                self._in_trade = True
                self._entry_price = levels.entry_price
                self._risk = levels.risk
                self._stop_loss = levels.initial_stop
                self._take_profit = levels.take_profit

        if self._in_trade:
            assert self._entry_price is not None
            assert self._risk is not None
            assert self._stop_loss is not None
            assert self._take_profit is not None
            self._stop_loss = updated_stop_loss(
                close=close,
                entry_price=self._entry_price,
                risk=self._risk,
                current_stop=self._stop_loss,
                break_even_rr=self.config.break_even_rr,
            )
            reason = exit_reason(
                low=low,
                high=high,
                stop_loss=self._stop_loss,
                take_profit=self._take_profit,
            )
            if reason is not None:
                self.log.info(f"Closing long position: {reason}")
                self._clear_trade_state()
                self._latch_exit(True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _update_bar_state(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.ema.update_raw(close)
        self._previous_close = close
        self._previous_low = bar.low.as_double()
        self._previous_ema = self.ema.value

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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

    def _clear_trade_state(self) -> None:
        self._in_trade = False
        self._entry_price = None
        self._risk = None
        self._stop_loss = None
        self._take_profit = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self._exit_pending = False
        self._previous_close = None
        self._previous_low = None
        self._previous_ema = None
        self._clear_trade_state()
