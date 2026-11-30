from __future__ import annotations

from collections import deque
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
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "macdma-indicator-combination-strategy"


class _RollingMean:
    """Maintain a fixed-period simple moving average in constant time."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.period:
            self.total -= self.values.popleft()
        self.value = self.total / len(self.values)


class _Macd:
    """Calculate the FMZ MACD line, signal line, and histogram."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def histogram(self) -> float:
        return self.line - float(self.signal.value)

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if self.fast.initialized and self.slow.initialized:
            self.line = float(self.fast.value) - float(self.slow.value)
            self.signal.update_raw(self.line)


def _signal_state(
    *,
    close: float,
    previous_close: float,
    macd: float,
    histogram: float,
    fast_ma: float,
    slow_ma: float,
    previous_macd: float,
    previous_fast_ma: float,
    previous_slow_ma: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long exit, and short exit flags."""

    long_entry = (
        macd > 0.0
        and fast_ma > slow_ma
        and histogram > 0.0
        and close > fast_ma
        and previous_close > previous_fast_ma
    )
    short_entry = (
        macd < 0.0
        and fast_ma < slow_ma
        and histogram < 0.0
        and close < fast_ma
        and previous_close < previous_fast_ma
    )
    long_exit = previous_macd < 0.0 or previous_fast_ma < previous_slow_ma
    short_exit = previous_macd > 0.0 or previous_fast_ma > previous_slow_ma
    return long_entry, short_entry, long_exit, short_exit


class MacdmaIndicatorCombinationStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    fast_ma_length: PositiveInt = 50
    slow_ma_length: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 6
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MacdmaIndicatorCombinationStrategy(Strategy):
    """Trade the FMZ MACD and moving-average regime on hourly bars.

    The strategy opens long only in a positive MACD, positive histogram, and
    bullish moving-average regime. It mirrors those conditions for shorts.
    Exits use the prior bar's MACD and moving averages, while protective stops
    use the current bar's high or low against the open position price.

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal closes
    the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The
    ``stop_loss_pct`` stop from the actual average entry (``avg_px_open``) is checked
    on every completed bar before the signal and pending gates, then latches (cancel
    open orders, keep closing) until flat with nothing pending. A net position without
    a strategy position record (restart) is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, ungated avg_px_open stop and exit latch.
    """

    def __init__(self, config: MacdmaIndicatorCombinationStrategyConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._reset_indicators()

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
            self._advance(data.close.as_double(), manage=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._advance(bar.close.as_double(), manage=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, long_exit, short_exit = signals

        if is_long and long_exit:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and short_exit:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_entry and not is_long:
            self._open_or_defer(OrderSide.BUY, bar.close.as_double(), reverse=is_short)
        elif short_entry and not is_short:
            self._open_or_defer(OrderSide.SELL, bar.close.as_double(), reverse=is_long)

    def _open_or_defer(self, side: OrderSide, price: float, *, reverse: bool) -> None:
        if reverse:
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
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _advance(self, close: float, *, manage: bool) -> tuple[bool, bool, bool, bool] | None:
        self._macd.update_raw(close)
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        initialized = self._macd.initialized and self._fast_ma.initialized and self._slow_ma.initialized
        result = None
        if manage and initialized and self._previous_ready:
            result = _signal_state(
                close=close,
                previous_close=self._previous_close,
                macd=self._macd.line,
                histogram=self._macd.histogram,
                fast_ma=self._fast_ma.value,
                slow_ma=self._slow_ma.value,
                previous_macd=self._previous_macd,
                previous_fast_ma=self._previous_fast_ma,
                previous_slow_ma=self._previous_slow_ma,
            )
        if initialized:
            self._previous_close = close
            self._previous_macd = self._macd.line
            self._previous_fast_ma = self._fast_ma.value
            self._previous_slow_ma = self._slow_ma.value
            self._previous_ready = True
        return result

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def _reset_indicators(self) -> None:
        self._macd = _Macd(
            int(self.config.macd_fast_length),
            int(self.config.macd_slow_length),
            int(self.config.macd_signal_length),
        )
        self._fast_ma = _RollingMean(int(self.config.fast_ma_length))
        self._slow_ma = _RollingMean(int(self.config.slow_ma_length))
        self._previous_close = 0.0
        self._previous_macd = 0.0
        self._previous_fast_ma = 0.0
        self._previous_slow_ma = 0.0
        self._previous_ready = False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._reset_indicators()
        self._exit_pending = False
        self._deferred_entry = None
