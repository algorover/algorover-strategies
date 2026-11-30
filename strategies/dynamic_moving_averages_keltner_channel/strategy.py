from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-moving-averages-keltner-channel"

def _entry_signal(
    previous_high: float,
    previous_low: float,
    high: float,
    low: float,
    close: float,
    moving_average: float,
) -> int:
    """Return 1 for a long entry, -1 for a short entry, or 0."""
    bullish = high > previous_high and low > previous_low and close > previous_high
    bearish = high < previous_high and low < previous_low and close < previous_low
    if bullish and not bearish and close > moving_average:
        return 1
    if bearish and not bullish and close < moving_average:
        return -1
    return 0


def _should_exit(position_side: int, close: float, moving_average: float) -> bool:
    """Return whether the source closes its named long or short entry."""
    if position_side > 0:
        return close < moving_average
    if position_side < 0:
        return close > moving_average
    return False


class _DynamicMovingAverage:
    """Maintain the Pine-style selectable SMA or EMA value."""

    def __init__(self, ma_type: str, period: int) -> None:
        self.ma_type = ma_type
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._ema: float | None = None

    @property
    def initialized(self) -> bool:
        return self._ema is not None if self.ma_type == "EMA" else len(self._values) == self.period

    @property
    def value(self) -> float:
        if self.ma_type == "EMA":
            if self._ema is None:
                raise RuntimeError("EMA has not received a value")
            return self._ema
        if len(self._values) < self.period:
            raise RuntimeError("SMA has not received enough values")
        return sum(self._values) / self.period

    def update(self, close: float) -> None:
        if self.ma_type == "EMA":
            alpha = 2.0 / (self.period + 1.0)
            self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema
            return
        self._values.append(close)

    def reset(self) -> None:
        self._values.clear()
        self._ema = None


class DynamicMovingAveragesKeltnerChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "SMA"
    sma_length: PositiveInt = 20
    ema_length: PositiveInt = 20
    atr_length_st: PositiveInt = 7
    factor_st: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00096


class DynamicMovingAveragesKeltnerChannel(Strategy):
    """Dynamic moving-average strategy migrated from FMZ strategy 436502.

    The source plots Keltner, Super Trend, support, and resistance values but
    does not use them for order entry or exit. Their numeric inputs remain in
    the configuration for source compatibility without altering execution.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the fixed ``entry_quantity`` is replaced
    by ``order_fraction``). An opposite signal closes reduce-only first and
    defers the new entry to ``on_position_closed``, which opens only when flat
    with no pending orders. An added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from
    the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicMovingAveragesKeltnerChannelConfig) -> None:
        super().__init__(config)
        if config.ma_type not in {"SMA", "EMA"}:
            raise ValueError("ma_type must be SMA or EMA")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        period = config.sma_length if config.ma_type == "SMA" else config.ema_length
        self.instrument: Instrument | None = None
        self._moving_average = _DynamicMovingAverage(config.ma_type, period)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._update_state(bar)
                return

        previous_high = self._previous_high
        previous_low = self._previous_low
        close = bar.close.as_double()
        self._moving_average.update(close)
        self._previous_high = bar.high.as_double()
        self._previous_low = bar.low.as_double()

        if (
            previous_high is None
            or previous_low is None
            or not self._moving_average.initialized
            or self._has_pending_orders()
        ):
            return

        moving_average = self._moving_average.value
        signal = _entry_signal(
            previous_high=previous_high,
            previous_low=previous_low,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            moving_average=moving_average,
        )
        if signal > 0:
            self._set_position(OrderSide.BUY, close)
        elif signal < 0:
            self._set_position(OrderSide.SELL, close)
        elif self.portfolio.is_net_long(self.config.instrument_id) and _should_exit(
            1,
            close,
            moving_average,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif self.portfolio.is_net_short(self.config.instrument_id) and _should_exit(
            -1,
            close,
            moving_average,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_state(self, bar: Bar) -> None:
        """Update the moving average and previous-bar comparison state."""
        self._moving_average.update(bar.close.as_double())
        self._previous_high = bar.high.as_double()
        self._previous_low = bar.low.as_double()

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _set_position(self, side: OrderSide, price: float) -> None:
        """Enter the signal side; close an opposite position first and open once flat."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return

        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._moving_average.reset()
        self._previous_high = None
        self._previous_low = None
