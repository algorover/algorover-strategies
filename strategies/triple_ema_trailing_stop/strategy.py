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


STRATEGY_SLUG = "triple-ema-trailing-stop"


def _crossed_over(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    """Return whether series A crossed strictly above series B."""
    return previous_a <= previous_b and a > b


def _crossed_under(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    """Return whether series A crossed strictly below series B."""
    return previous_a >= previous_b and a < b


def _entry_direction(
    previous_fast: float,
    previous_middle: float,
    fast: float,
    middle: float,
    slow: float,
    close: float,
    previous_close: float,
    buffer: float,
) -> OrderSide | None:
    """Return the FMZ entry side, or None when neither strict signal is valid."""
    if (
        _crossed_over(previous_fast, previous_middle, fast, middle)
        and close > slow
        and fast > slow
        and middle > slow
        and close > previous_close + buffer
    ):
        return OrderSide.BUY
    if (
        _crossed_under(previous_fast, previous_middle, fast, middle)
        and close < slow
        and fast < slow
        and middle < slow
        and close < previous_close - buffer
    ):
        return OrderSide.SELL
    return None


def _next_stop(
    side: OrderSide,
    close: float,
    start_price: float,
    current_stop: float,
    stop_distance: float,
    trailing_distance: float,
) -> float:
    """Return the next close-driven stop level using the source asymmetry."""
    if side == OrderSide.BUY and close > start_price + trailing_distance:
        return max(current_stop, close - trailing_distance)
    if side == OrderSide.SELL and close < start_price - stop_distance:
        return min(current_stop, close + trailing_distance)
    return current_stop


class TripleEmaTrailingStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 5
    ema_middle: PositiveInt = 20
    ema_slow: PositiveInt = 50
    stop_loss_ticks: PositiveInt = 100
    trailing_stop_ticks: PositiveInt = 130
    buffer_ticks: PositiveInt = 15
    price_multiplier: PositiveInt = 1000
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001223
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0015


class TripleEmaTrailingStop(Strategy):
    """Bidirectional triple-EMA crossover strategy with a trailing stop.

    Signals and stop updates use completed one-minute bars, matching the FMZ
    source's close-based calculations. Same-side entries are ignored to preserve
    zero pyramiding.

    Managed runtime (Strategy Refactor V3): every opening is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy fixed 1 HYPE) against
    the Runtime exposure snapshot. An opposite signal closes the old side reduce-only
    first and opens the new side only from ``on_position_closed`` once flat with no
    pending orders. The source stop/trailing stop closes through a persistent exit
    latch (cancel orders, reduce-only close until flat with nothing pending). After a
    restart the stop is rebuilt from the actual average fill; a position without an
    average price is latch-closed.
    """

    def __init__(self, config: TripleEmaTrailingStopConfig) -> None:
        super().__init__(config)
        if not config.ema_fast < config.ema_middle < config.ema_slow:
            raise ValueError("EMA periods must satisfy fast < middle < slow")
        if config.stop_loss_ticks < 1 or config.trailing_stop_ticks < 1:
            raise ValueError("stop_loss_ticks and trailing_stop_ticks must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(config.ema_fast)
        self._middle_ema = ExponentialMovingAverage(config.ema_middle)
        self._slow_ema = ExponentialMovingAverage(config.ema_slow)
        self._previous_fast: float | None = None
        self._previous_middle: float | None = None
        self._previous_close: float | None = None
        self._start_price: float | None = None
        self._stop_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @property
    def _tick_denominator(self) -> float:
        return float(100 * self.config.price_multiplier)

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_fast = self._previous_fast
        previous_middle = self._previous_middle
        previous_close = self._previous_close
        fast, middle, slow, close, ready = self._update_indicators(bar)
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if (
            not ready
            or previous_fast is None
            or previous_middle is None
            or previous_close is None
        ):
            return

        if self._apply_stop(close):
            return

        side = _entry_direction(
            previous_fast,
            previous_middle,
            fast,
            middle,
            slow,
            close,
            previous_close,
            self.config.buffer_ticks / self._tick_denominator,
        )
        if side is not None:
            self._enter_or_reverse(side, close)

    def _update_indicators(self, bar: Bar) -> tuple[float, float, float, float, bool]:
        """Update EMAs and return fast, middle, slow, close, and readiness."""
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._middle_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        ready = (
            self._fast_ema.initialized
            and self._middle_ema.initialized
            and self._slow_ema.initialized
        )
        if not ready:
            self._previous_close = close
            return 0.0, 0.0, 0.0, close, False

        fast = float(self._fast_ema.value)
        middle = float(self._middle_ema.value)
        slow = float(self._slow_ema.value)
        self._previous_fast = fast
        self._previous_middle = middle
        self._previous_close = close
        return fast, middle, slow, close, True

    def _apply_stop(self, close: float) -> bool:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._start_price = None
            self._stop_price = None
            return False
        stop_distance = self.config.stop_loss_ticks / self._tick_denominator
        if self._start_price is None or self._stop_price is None:
            # Restart or untracked fill: rebuild the source stop from the actual average.
            average = self._average_entry_price()
            if average is None or average <= 0.0:
                self._latch_exit()
                return True
            self._start_price = average
            self._stop_price = average - stop_distance if is_long else average + stop_distance

        side = OrderSide.BUY if is_long else OrderSide.SELL
        trailing_distance = self.config.trailing_stop_ticks / self._tick_denominator
        self._stop_price = _next_stop(
            side,
            close,
            self._start_price,
            self._stop_price,
            stop_distance,
            trailing_distance,
        )
        stop_hit = close <= self._stop_price if is_long else close >= self._stop_price
        if not stop_hit:
            return False

        self._latch_exit()
        return True

    def _enter_or_reverse(self, side: OrderSide, close: float) -> None:
        if self._has_pending_orders():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the old side first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._start_price = None
        self._stop_price = None
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending_orders():
            return
        self._deferred_entry = None
        self._enter(*deferred)

    def _enter(self, side: OrderSide, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

        self._start_price = close
        stop_distance = self.config.stop_loss_ticks / self._tick_denominator
        self._stop_price = close - stop_distance if side == OrderSide.BUY else close + stop_distance

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if not self._is_flat():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        self._start_price = None
        self._stop_price = None
        return False

    def _is_flat(self) -> bool:
        return not (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._middle_ema.reset()
        self._slow_ema.reset()
        self._previous_fast = None
        self._previous_middle = None
        self._previous_close = None
        self._start_price = None
        self._stop_price = None
        self._exit_pending = False
        self._deferred_entry = None
