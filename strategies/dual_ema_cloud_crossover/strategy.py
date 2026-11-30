from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


STRATEGY_SLUG = "dual-ema-cloud-crossover"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


def crossed_above(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> bool:
    """Match Pine crossover semantics on two completed bars."""
    return previous_fast <= previous_slow and current_fast > current_slow


def crossed_below(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> bool:
    """Match Pine crossunder semantics on two completed bars."""
    return previous_fast >= previous_slow and current_fast < current_slow


class MovingAverageState:
    """Maintain an SMA or EMA without relying on extension-type introspection."""

    def __init__(self, length: int, kind: str) -> None:
        self.length = length
        self.kind = kind
        self.values: deque[float] = deque(maxlen=length)
        self.value = 0.0
        self.samples = 0

    @property
    def initialized(self) -> bool:
        return self.samples >= self.length

    def update(self, value: float) -> None:
        self.samples += 1
        if self.kind == "SMA":
            self.values.append(value)
            self.value = sum(self.values) / len(self.values)
            return

        if self.samples == 1:
            self.value = value
        else:
            alpha = 2.0 / (self.length + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0
        self.samples = 0


class DualEmaCloudCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the source EMA clouds and long-only SMA bot."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "EMA"
    source: str = "hl2"
    cloud_1_short: PositiveInt = 8
    cloud_1_long: PositiveInt = 9
    cloud_2_short: PositiveInt = 5
    cloud_2_long: PositiveInt = 13
    cloud_3_short: PositiveInt = 34
    cloud_3_long: PositiveInt = 50
    cloud_4_short: PositiveInt = 72
    cloud_4_long: PositiveInt = 89
    cloud_5_short: PositiveInt = 180
    cloud_5_long: PositiveInt = 200
    trade_short_period: PositiveInt = 20
    trade_long_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0023


class DualEmaCloudCrossover(Strategy):
    """Preserve the completed daily-bar behavior of FMZ strategy 445825.

    Managed runtime: one long position sized by ``capital_fraction_decision`` against the
    Runtime exposure snapshot (current equity, gross position, reserved opening orders).
    The added ``stop_loss_pct`` loss exit (not in the source) is checked on completed bars
    from the actual average fill and latches a reduce-only exit (cancel orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    ``quantity``; stop_loss_pct loss exit and exit latch.
    """

    _SUPPORTED_SOURCES = {"hl2", "high", "low", "open", "close", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: DualEmaCloudCrossoverConfig) -> None:
        if config.ma_type not in {"EMA", "SMA"}:
            raise ValueError("ma_type must be EMA or SMA")
        if config.source not in self._SUPPORTED_SOURCES:
            raise ValueError("source is not supported")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self._exit_pending = False
        self._deferred_entry = None
        self.instrument: Instrument | None = None
        cloud_lengths = (
            config.cloud_1_short,
            config.cloud_1_long,
            config.cloud_2_short,
            config.cloud_2_long,
            config.cloud_3_short,
            config.cloud_3_long,
            config.cloud_4_short,
            config.cloud_4_long,
            config.cloud_5_short,
            config.cloud_5_long,
        )
        self.cloud_averages = [MovingAverageState(length, config.ma_type) for length in cloud_lengths]
        self.trade_short = MovingAverageState(config.trade_short_period, "SMA")
        self.trade_long = MovingAverageState(config.trade_long_period, "SMA")
        self.previous_trade_values: tuple[float, float] | None = None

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
            self._update_averages(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous = self.previous_trade_values
        self._update_averages(bar)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar, is_long=True)):
            if self._latch_exit(is_long):
                return
            is_long = False
        if previous is None or not self.trade_short.initialized or not self.trade_long.initialized:
            return

        buy_signal = crossed_above(
            previous[0],
            previous[1],
            self.trade_short.value,
            self.trade_long.value,
        )
        sell_signal = crossed_below(
            previous[0],
            previous[1],
            self.trade_short.value,
            self.trade_long.value,
        )

        if buy_signal and not is_long:
            if not self._has_pending():
                self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell_signal and is_long:
            self._close_long_position()

    def _update_averages(self, bar: Bar) -> None:
        """Update cloud values from the selected source and trade values from close."""
        source_value = self._source_value(bar)
        for average in self.cloud_averages:
            average.update(source_value)

        self.trade_short.update(bar.close.as_double())
        self.trade_long.update(bar.close.as_double())
        self.previous_trade_values = (self.trade_short.value, self.trade_long.value)

    def _source_value(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self.config.source == "high":
            return high
        if self.config.source == "low":
            return low
        if self.config.source == "open":
            return open_price
        if self.config.source == "close":
            return close
        if self.config.source == "hlc3":
            return (high + low + close) / 3.0
        if self.config.source == "hlcc4":
            return (high + low + close + close) / 4.0
        if self.config.source == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return (high + low) / 2.0

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _close_long_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._close_long_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        for average in self.cloud_averages:
            average.reset()
        self.trade_short.reset()
        self.trade_long.reset()
        self.previous_trade_values = None
