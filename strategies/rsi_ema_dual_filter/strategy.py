from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ema-dual-filter"


def source_entry_signals(
    *,
    close_price: float,
    rsi_value: float,
    fast_ma: float,
    slow_ma: float,
    trend_filter: bool,
    rsi_overbought: float,
    rsi_oversold: float,
) -> tuple[bool, bool]:
    """Return the FMZ long and short entry decisions for one closed bar."""
    long_signal = fast_ma > slow_ma and rsi_value < rsi_oversold
    short_signal = fast_ma < slow_ma and rsi_value > rsi_overbought
    if trend_filter:
        long_signal = long_signal and close_price > slow_ma
        short_signal = short_signal and close_price < slow_ma
    return long_signal, short_signal


def source_exit_levels(
    *,
    position_direction: int,
    close_price: float,
    highest_price: float,
    lowest_price: float,
    ticker_size: float,
    trailing_stop_percent: float,
    stop_loss_percent: float,
) -> tuple[float, float]:
    """Return the fixed and trailing stop levels emitted by the FMZ source."""
    trail_offset_ticks = close_price / ticker_size * trailing_stop_percent * 0.01
    trail_offset_price = trail_offset_ticks * ticker_size
    fixed_stop = close_price * (1.0 - stop_loss_percent / 100.0)
    if position_direction > 0:
        trailing_stop = highest_price - trail_offset_price
    else:
        trailing_stop = lowest_price + trail_offset_price
    return fixed_stop, trailing_stop


class _WilderRsi:
    """Small Wilder RSI implementation matching Pine's rma-based formula."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.average_gain is not None and self.average_loss is not None

    def update(self, close_price: float) -> None:
        if self.previous is None:
            self.previous = close_price
            return
        change = close_price - self.previous
        self.previous = close_price
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            assert self.average_gain is not None
            assert self.average_loss is not None
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0
        elif self.average_gain == 0.0:
            self.value = 0.0
        else:
            ratio = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + ratio)

    def reset(self) -> None:
        self.__init__(self.period)


class _MovingAverage:
    """Calculate the source-selectable SMA or EMA without enum assumptions."""

    def __init__(self, period: int, average_type: str) -> None:
        self.period = period
        self.average_type = average_type
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self.initialized = False

    def update(self, close_price: float) -> None:
        if not self.initialized:
            self.values.append(close_price)
            if len(self.values) < self.period:
                return
            self.value = sum(self.values) / self.period
            self.initialized = True
            return
        if self.average_type == "SMA":
            self.values.append(close_price)
            self.value = sum(self.values) / self.period
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * close_price + (1.0 - alpha) * self.value

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0
        self.initialized = False


class RsiEmaDualFilterStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the representable FMZ inputs and managed order sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    rsi_overbought: PositiveFloat = 90.0
    rsi_oversold: PositiveFloat = 10.0
    slow_ma_length: PositiveInt = 200
    fast_ma_length: PositiveInt = 50
    ma_type: str = "EMA"
    ticker_size: PositiveFloat = 0.5
    trend_filter: bool = True
    trailing_stop_percent: PositiveFloat = 1.0
    stop_loss_percent: PositiveFloat = 0.3
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.006113
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074


class RsiEmaDualFilterStrategy(Strategy):
    """Bar-close implementation of FMZ strategy 445832.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``order_quantity``. Position direction is read from the portfolio instead of a
    local fill counter; reversals close reduce-only first and open only once flat;
    source stop exits latch reduce-only closes; a position without recorded stop
    state (for example after a restart) re-arms the trail from its average fill.
    """

    def __init__(self, config: RsiEmaDualFilterStrategyConfig) -> None:
        super().__init__(config)
        if config.ma_type not in {"EMA", "SMA"}:
            raise ValueError("ma_type must be EMA or SMA")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in [0.01, 100)")
        if not 0.01 <= config.trailing_stop_percent < 100.0:
            raise ValueError("trailing_stop_percent must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.rsi = _WilderRsi(config.rsi_length)
        self.fast_ma = _MovingAverage(config.fast_ma_length, config.ma_type)
        self.slow_ma = _MovingAverage(config.slow_ma_length, config.ma_type)
        self._state_direction = 0
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None
        self._last_long_entry_ns = 0
        self._last_short_entry_ns = 0
        self._highest_price = 0.0
        self._lowest_price = 0.0
        self._fixed_stop: float | None = None
        self._trailing_stop: float | None = None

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
        self._update_indicators(bar)
        self._last_close = bar.close.as_double()
        direction = self._direction()
        if self._exit_pending:
            if self._latch_exit(direction):
                return
            direction = 0
        self._sync_exit_state(direction)
        if self._exit_pending or self._has_pending() or not self._indicators_ready():
            return

        if direction != 0:
            if self._stop_was_touched(bar, direction):
                self._latch_exit(direction)
                return
            self._refresh_exit_levels(bar, direction)

        close_price = bar.close.as_double()
        long_signal, short_signal = source_entry_signals(
            close_price=close_price,
            rsi_value=self.rsi.value,
            fast_ma=self.fast_ma.value,
            slow_ma=self.slow_ma.value,
            trend_filter=self.config.trend_filter,
            rsi_overbought=self.config.rsi_overbought,
            rsi_oversold=self.config.rsi_oversold,
        )
        five_minutes_ns = 5 * 60 * 1_000_000_000
        if long_signal and bar.ts_event - self._last_long_entry_ns > five_minutes_ns:
            self._last_long_entry_ns = bar.ts_event
            self._submit_target(1, direction)
        if short_signal and bar.ts_event - self._last_short_entry_ns > five_minutes_ns:
            self._last_short_entry_ns = bar.ts_event
            self._submit_target(-1, direction)

    def _direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _sync_exit_state(self, direction: int) -> None:
        """Arm the source trail from the average fill whenever the direction changes.

        This also re-arms a position found without recorded state after a restart.
        """
        if direction == self._state_direction:
            return
        self._state_direction = direction
        if direction == 0:
            self._clear_exit_state()
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            self._latch_exit(direction)
            return
        fill_price = float(positions[0].avg_px_open)
        self._highest_price = fill_price
        self._lowest_price = fill_price
        self._fixed_stop = None
        self._trailing_stop = None

    def _latch_exit(self, direction: int) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if direction != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True, tags=["EXIT"])
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _update_indicators(self, bar: Bar) -> None:
        """Update every source indicator once for a completed bar."""
        close_price = bar.close.as_double()
        self.rsi.update(close_price)
        self.fast_ma.update(close_price)
        self.slow_ma.update(close_price)

    def _indicators_ready(self) -> bool:
        return self.rsi.initialized and self.fast_ma.initialized and self.slow_ma.initialized

    def _stop_was_touched(self, bar: Bar, direction: int) -> bool:
        """Evaluate stop levels created from the preceding completed bar."""
        if self._fixed_stop is None or self._trailing_stop is None:
            return False
        if direction > 0:
            return bar.low.as_double() <= max(self._fixed_stop, self._trailing_stop)
        return bar.high.as_double() >= min(self._fixed_stop, self._trailing_stop)

    def _refresh_exit_levels(self, bar: Bar, direction: int) -> None:
        """Refresh the source's per-bar fixed stop and trailing offset."""
        high_price = bar.high.as_double()
        low_price = bar.low.as_double()
        self._highest_price = max(self._highest_price, high_price)
        self._lowest_price = min(self._lowest_price, low_price)
        self._fixed_stop, self._trailing_stop = source_exit_levels(
            position_direction=direction,
            close_price=bar.close.as_double(),
            highest_price=self._highest_price,
            lowest_price=self._lowest_price,
            ticker_size=self.config.ticker_size,
            trailing_stop_percent=self.config.trailing_stop_percent,
            stop_loss_percent=self.config.stop_loss_percent,
        )

    def _submit_target(self, direction: int, current_direction: int) -> None:
        """Move to the source target direction: close first, open only when flat."""
        if direction == current_direction or self._has_pending():
            return
        if current_direction != 0:
            self._pending_reversal = direction
            self.close_all_positions(self.config.instrument_id, reduce_only=True, tags=["EXIT"])
            return
        self._pending_reversal = 0
        self._enter(direction, float(self._last_close))

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        self._pending_reversal = 0
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._direction() != 0 or self._has_pending():
            return
        self._enter(target, self._last_close)

    def _enter(self, direction: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
            tags=["ENTRY"],
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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

    def _clear_exit_state(self) -> None:
        self._highest_price = 0.0
        self._lowest_price = 0.0
        self._fixed_stop = None
        self._trailing_stop = None

    def on_stop(self) -> None:
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.fast_ma.reset()
        self.slow_ma.reset()
        self._state_direction = 0
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
        self._last_long_entry_ns = 0
        self._last_short_entry_ns = 0
        self._clear_exit_state()
