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


STRATEGY_SLUG = "triple-moving-average-channel-trend-following"


class _MovingAverage:
    """Maintain a Pine-compatible EMA or a rolling SMA for one price source."""

    def __init__(self, period: int, average_type: str) -> None:
        self.period = period
        self.average_type = average_type
        self.values: deque[float] = deque(maxlen=period)
        self.ema: float | None = None

    def update(self, value: float) -> float | None:
        if self.average_type == "EMA":
            alpha = 2.0 / (self.period + 1.0)
            self.ema = value if self.ema is None else alpha * value + (1.0 - alpha) * self.ema
            return self.ema
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period

    def reset(self) -> None:
        self.values.clear()
        self.ema = None


class TripleMovingAverageChannelTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    moving_average_type: str = "EMA"
    fast_period: PositiveInt = 9
    medium_period: PositiveInt = 21
    slow_period: PositiveInt = 50
    source_1: str = "close"
    source_2: str = "close"
    source_3: str = "close"
    exit_by_moving_average: bool = True
    exit_by_take_profit_stop_loss: bool = False
    take_profit_pct: PositiveFloat = 12.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3
    loss_exit_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class TripleMovingAverageChannelTrendFollowing(Strategy):
    """Trade fresh bullish or bearish alignments of three moving averages.

    FMZ strategy 431286 enters long when fast > medium > slow becomes true and
    enters short when fast < medium < slow becomes true. An open position exits
    when its alignment ends if the moving-average exit is enabled. Optional
    take-profit and stop-loss levels are fixed from the signal-bar close.

    Strategy Refactor V3 (2026-09-26): the source full-balance ``notional_fraction`` 1.0
    maps to ``leverage`` 1 x ``order_fraction`` 1.0 of initial capital under the shared
    managed decision with the Runtime exposure snapshot (envelope 1.0, so new entries are
    rejected while current equity is below initial capital). The optional source
    take-profit/stop mode is off in the preset, so an always-on ``loss_exit_pct`` stop
    (not in the source) from the actual average entry cancels orders and latches
    reduce-only closes until flat with nothing pending.
    """

    _PRICE_SOURCES = {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: TripleMovingAverageChannelTrendFollowingConfig) -> None:
        super().__init__(config)
        average_type = config.moving_average_type.upper()
        if average_type not in {"EMA", "SMA"}:
            raise ValueError("moving_average_type must be EMA or SMA")
        sources = (config.source_1, config.source_2, config.source_3)
        if any(source not in self._PRICE_SOURCES for source in sources):
            raise ValueError("price sources must be valid Pine bar sources")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if not 0.1 <= config.loss_exit_pct <= 99.99:
            raise ValueError("loss_exit_pct must be between 0.1 and 99.99")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sources = sources
        self._averages = (
            _MovingAverage(int(config.fast_period), average_type),
            _MovingAverage(int(config.medium_period), average_type),
            _MovingAverage(int(config.slow_period), average_type),
        )
        self._previous_long = False
        self._previous_short = False
        self._long_take_profit: float | None = None
        self._long_stop_loss: float | None = None
        self._short_take_profit: float | None = None
        self._short_stop_loss: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar, is_long=is_long)):
            self._clear_exit_prices()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self.config.exit_by_take_profit_stop_loss and (
            (is_long and self._long_stop_loss is None)
            or (is_short and self._short_stop_loss is None)
        ):
            # Restart without the optional source levels: rebuild them from the actual fill.
            entry = self._entry_price()
            if entry is not None:
                self._set_exit_prices(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        if signal is None or self._has_pending():
            return

        exit_position = False
        if is_long:
            exit_position = (
                self.config.exit_by_moving_average and signal["long_exit"]
            ) or (
                self.config.exit_by_take_profit_stop_loss
                and self._long_price_exit(bar)
            )
        elif is_short:
            exit_position = (
                self.config.exit_by_moving_average and signal["short_exit"]
            ) or (
                self.config.exit_by_take_profit_stop_loss
                and self._short_price_exit(bar)
            )
        if exit_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_prices()
            return

        if is_long or is_short:
            return
        close = bar.close.as_double()
        if signal["long_entry"]:
            if self._enter(OrderSide.BUY, close):
                self._set_exit_prices(OrderSide.BUY, close)
        elif signal["short_entry"]:
            if self._enter(OrderSide.SELL, close):
                self._set_exit_prices(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> dict[str, bool] | None:
        values = tuple(self._source_value(bar, source) for source in self._sources)
        ma_values = tuple(
            average.update(value) for average, value in zip(self._averages, values)
        )
        if any(value is None for value in ma_values):
            return None
        fast, medium, slow = ma_values
        assert fast is not None and medium is not None and slow is not None
        long_condition = fast > medium > slow
        short_condition = fast < medium < slow

        # The returned flags encode Pine's current/previous-bar transition checks.
        signal = {
            "long_entry": long_condition and not self._previous_long,
            "short_entry": short_condition and not self._previous_short,
            "long_exit": self._previous_long and not long_condition,
            "short_exit": self._previous_short and not short_condition,
        }
        self._previous_long = long_condition
        self._previous_short = short_condition
        return signal

    @staticmethod
    def _source_value(bar: Bar, source: str) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if source == "open":
            return open_price
        if source == "high":
            return high
        if source == "low":
            return low
        if source == "close":
            return close
        if source == "hl2":
            return (high + low) / 2.0
        if source == "hlc3":
            return (high + low + close) / 3.0
        if source == "hlcc4":
            return (high + low + 2.0 * close) / 4.0
        return (open_price + high + low + close) / 4.0

    def _set_exit_prices(self, side: OrderSide, close: float) -> None:
        if not self.config.exit_by_take_profit_stop_loss:
            self._clear_exit_prices()
            return
        take_profit = float(self.config.take_profit_pct) / 100.0
        stop_loss = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._long_take_profit = close * (1.0 + take_profit)
            self._long_stop_loss = close * (1.0 - stop_loss)
        else:
            self._short_take_profit = close * (1.0 - take_profit)
            self._short_stop_loss = close * (1.0 + stop_loss)

    def _long_price_exit(self, bar: Bar) -> bool:
        stop_tolerance = (
            max(abs(self._long_stop_loss), 1.0) * 1e-12
            if self._long_stop_loss is not None
            else 0.0
        )
        target_tolerance = (
            max(abs(self._long_take_profit), 1.0) * 1e-12
            if self._long_take_profit is not None
            else 0.0
        )
        stop_hit = (
            self._long_stop_loss is not None
            and bar.low.as_double() <= self._long_stop_loss + stop_tolerance
        )
        target_hit = (
            self._long_take_profit is not None
            and bar.high.as_double() >= self._long_take_profit - target_tolerance
        )
        return stop_hit or target_hit

    def _short_price_exit(self, bar: Bar) -> bool:
        stop_tolerance = (
            max(abs(self._short_stop_loss), 1.0) * 1e-12
            if self._short_stop_loss is not None
            else 0.0
        )
        target_tolerance = (
            max(abs(self._short_take_profit), 1.0) * 1e-12
            if self._short_take_profit is not None
            else 0.0
        )
        stop_hit = (
            self._short_stop_loss is not None
            and bar.high.as_double() >= self._short_stop_loss - stop_tolerance
        )
        target_hit = (
            self._short_take_profit is not None
            and bar.low.as_double() <= self._short_take_profit + target_tolerance
        )
        return stop_hit or target_hit

    def _clear_exit_prices(self) -> None:
        self._long_take_profit = None
        self._long_stop_loss = None
        self._short_take_profit = None
        self._short_stop_loss = None

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.loss_exit_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for average in self._averages:
            average.reset()
        self._previous_long = False
        self._previous_short = False
        self._clear_exit_prices()
        self._exit_pending = False
        self._deferred_entry = None
