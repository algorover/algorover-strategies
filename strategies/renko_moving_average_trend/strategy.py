from __future__ import annotations

from datetime import datetime, timedelta, timezone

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


STRATEGY_SLUG = "renko-moving-average-trend"

def minute_in_session(minute: int, start: int, end: int) -> bool:
    """Return whether a UTC minute is in a start-inclusive session."""
    return start <= minute < end


def crossover_signal(
    previous_close: float | None,
    previous_average: float | None,
    close: float,
    average: float,
) -> str | None:
    """Return the Pine-compatible close and average crossover direction."""
    if previous_close is None or previous_average is None:
        return None
    if close > average and previous_close <= previous_average:
        return "long"
    if close < average and previous_close >= previous_average:
        return "short"
    return None


def bar_exit_reason(
    *,
    side: str,
    entry_price: float,
    high: float,
    low: float,
    price_increment: float,
    take_profit_ticks: int,
    stop_loss_ticks: int,
    trailing_stop_ticks: int,
    trailing_offset_ticks: int,
    peak_price: float,
) -> tuple[str | None, float]:
    """Evaluate tick-based exits and return the reason plus updated peak.

    A zero input disables its corresponding Pine exit component. Pine trailing
    exits require both an activation distance and an offset, so a zero offset
    leaves trailing disabled. Fixed stops take precedence when a bar spans
    multiple levels because the intrabar path is unavailable.
    """
    if side not in {"long", "short"}:
        raise ValueError("side must be long or short")
    if price_increment <= 0:
        raise ValueError("price_increment must be positive")

    if side == "long":
        updated_peak = max(peak_price, high)
        if stop_loss_ticks > 0 and low <= entry_price - stop_loss_ticks * price_increment:
            return "stop_loss", updated_peak
        if (
            trailing_stop_ticks > 0
            and trailing_offset_ticks > 0
            and updated_peak >= entry_price + trailing_stop_ticks * price_increment
            and low <= updated_peak - trailing_offset_ticks * price_increment
        ):
            return "trailing_stop", updated_peak
        if take_profit_ticks > 0 and high >= entry_price + take_profit_ticks * price_increment:
            return "take_profit", updated_peak
        return None, updated_peak

    updated_peak = min(peak_price, low)
    if stop_loss_ticks > 0 and high >= entry_price + stop_loss_ticks * price_increment:
        return "stop_loss", updated_peak
    if (
        trailing_stop_ticks > 0
        and trailing_offset_ticks > 0
        and updated_peak <= entry_price - trailing_stop_ticks * price_increment
        and high >= updated_peak + trailing_offset_ticks * price_increment
    ):
        return "trailing_stop", updated_peak
    if take_profit_ticks > 0 and low <= entry_price - take_profit_ticks * price_increment:
        return "take_profit", updated_peak
    return None, updated_peak


class RenkoMovingAverageTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 22
    take_profit_ticks: int = 300
    stop_loss_ticks: int = 200
    trailing_stop_ticks: int = 200
    trailing_offset_ticks: int = 0
    session_start: int = 300
    session_end: int = 960
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RenkoMovingAverageTrend(Strategy):
    """Trade close crossovers of a 22-period EMA of bar HL2.

    Entries are limited to the source 05:00-16:00 UTC session. Opposite entry
    signals reverse an existing position. Profit, loss, and trailing distances
    retain the source's tick units and are evaluated from each bar's range.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. A reversal closes the open position reduce-only
    first; the new side is deferred to ``on_position_closed`` and opens only once flat
    with no pending orders. Tick exits are measured from the actual average entry price
    (so they survive a restart), run before the pending-order check, and latch (cancel
    open orders, keep closing) until flat; ``stop_loss_ticks`` must stay positive.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, flat/pending-guarded
    reversal, average-entry tick exits and exit latch.
    """

    def __init__(self, config: RenkoMovingAverageTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0 <= config.session_start < config.session_end <= 1440:
            raise ValueError("session must be ordered UTC minutes within one day")
        exit_values = (
            config.take_profit_ticks,
            config.stop_loss_ticks,
            config.trailing_stop_ticks,
            config.trailing_offset_ticks,
        )
        if any(value < 0 for value in exit_values):
            raise ValueError("exit tick values must be non-negative")
        if config.stop_loss_ticks < 1:
            raise ValueError("stop_loss_ticks must be at least 1 so a loss exit always exists")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._previous_close: float | None = None
        self._previous_average: float | None = None
        self._position_side: str | None = None
        self._peak_price: float | None = None
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self._exit_pending = False
        self._stopping = False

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
        signal = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry_side = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Exits run before the pending-order check so a pending order never masks a stop.
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
        elif in_position and self._exit_triggered(bar, is_long=is_long):
            self._clear_position_state()
            self._latch_exit(in_position)
            return
        if self._has_pending():
            return

        if signal is None:
            return
        close = bar.close.as_double()
        if signal == "long":
            if not is_long:
                self._set_position(OrderSide.BUY, close, opposite_open=is_short)
        else:
            if not is_short:
                self._set_position(OrderSide.SELL, close, opposite_open=is_long)

    def _exit_triggered(self, bar: Bar, *, is_long: bool) -> bool:
        """Evaluate the source tick exits from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        side = "long" if is_long else "short"
        if self._position_side != side or self._peak_price is None:
            self._position_side = side
            self._peak_price = entry
        reason, self._peak_price = bar_exit_reason(
            side=side,
            entry_price=entry,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            price_increment=self.instrument.price_increment.as_double(),
            take_profit_ticks=self.config.take_profit_ticks,
            stop_loss_ticks=self.config.stop_loss_ticks,
            trailing_stop_ticks=self.config.trailing_stop_ticks,
            trailing_offset_ticks=self.config.trailing_offset_ticks,
            peak_price=self._peak_price,
        )
        return reason is not None

    def _set_position(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        """Close an opposite position first; open only once flat (see on_position_closed)."""
        if opposite_open:
            self._pending_entry_side = side
            self._pending_entry_price = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        close = bar.close.as_double()
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._ema.update_raw(hl2)
        if not self._ema.initialized:
            return None

        average = float(self._ema.value)
        signal = crossover_signal(
            self._previous_close,
            self._previous_average,
            close,
            average,
        )
        self._previous_close = close
        self._previous_average = average
        if not trade or signal is None:
            return None

        bar_open_ns = bar.ts_event - 3_600_000_000_000
        bar_open = datetime.fromtimestamp(bar_open_ns / 1_000_000_000, tz=timezone.utc)
        minute = bar_open.hour * 60 + bar_open.minute
        if not minute_in_session(minute, self.config.session_start, self.config.session_end):
            return None
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._clear_position_state()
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

    def on_position_closed(self, event) -> None:
        """Reset exit state; submit a deferred reversal only after the prior position is flat."""
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_position_state()
        if self._stopping or self._pending_entry_side is None:
            return
        side = self._pending_entry_side
        self._pending_entry_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._pending_entry_price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry_side = None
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

    def _clear_position_state(self) -> None:
        self._position_side = None
        self._peak_price = None

    def on_stop(self) -> None:
        self._stopping = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._previous_close = None
        self._previous_average = None
        self._clear_position_state()
        self._pending_entry_side = None
        self._exit_pending = False
        self._stopping = False
