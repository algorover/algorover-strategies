from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _ema_cross_signal(
    previous_short: float,
    previous_long: float,
    current_short: float,
    current_long: float,
) -> int:
    """Return 1 for a bullish cross, -1 for a bearish cross, or 0."""
    if previous_short <= previous_long and current_short > current_long:
        return 1
    if previous_short >= previous_long and current_short < current_long:
        return -1
    return 0


def _utc_hour(timestamp_ns: int) -> int:
    """Return the UTC hour represented by a nanosecond Unix timestamp."""
    return (timestamp_ns // 3_600_000_000_000) % 24


def _price_exit_triggered(
    long_only: bool,
    low: float,
    high: float,
    stop_loss_level: float,
    target_level: float,
) -> bool:
    """Apply the source strategy's strict stop and target comparisons."""
    if long_only:
        return low < stop_loss_level or high > target_level
    return high > stop_loss_level or low < target_level


STRATEGY_SLUG = "ema-crossover-quantitative-trading-strategy"


class EmaCrossoverQuantitativeTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 11
    long_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 1.0
    target_pct: PositiveFloat = 3.0
    long_only: bool = True
    intraday: bool = True
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class EmaCrossoverQuantitativeTradingStrategy(Strategy):
    """Hourly EMA cross strategy migrated from FMZ strategy 440361.

    ``long_only`` preserves the Pine input semantics: true enables only long
    trades, while false enables only short trades. Stops and targets are
    evaluated from bar extremes and close positions with market orders.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the fixed one-unit quantity).
    Every close cancels open orders and latches a reduce-only close until flat with
    nothing pending. A position found without stored levels (e.g. after a restart) has
    its stop/target rebuilt from the cached ``avg_px_open`` with the preset percentages;
    a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart level rebuild and
    exit latch.
    """

    def __init__(
        self,
        config: EmaCrossoverQuantitativeTradingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.short_period >= config.long_period:
            raise ValueError("short_period must be less than long_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self._short_ema = ExponentialMovingAverage(config.short_period)
        self._long_ema = ExponentialMovingAverage(config.long_period)
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._running_position = False
        self._stop_loss_level: float | None = None
        self._target_level: float | None = None
        self._exit_pending = False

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_short = self._previous_short
        previous_long = self._previous_long
        current_short, current_long, ready = self._update_indicators(bar)
        if not ready or previous_short is None or previous_long is None:
            return

        cross = _ema_cross_signal(
            previous_short,
            previous_long,
            current_short,
            current_long,
        )
        hour = _utc_hour(bar.ts_event)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and (
            not self._running_position or self._stop_loss_level is None
        ):
            self._rebuild_levels(is_long=is_long)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return

        if self._running_position:
            if self._should_exit(bar, cross) or (self.config.intraday and hour >= 15):
                self._close_position()
            return

        if self._has_pending_orders() or hour > 15:
            return

        if cross == 1 and self.config.long_only:
            self._open_position(OrderSide.BUY, bar.close.as_double())
        elif cross == -1 and not self.config.long_only:
            self._open_position(OrderSide.SELL, bar.close.as_double())

        # Pine evaluates its intraday square-off after entry conditions.
        if self._running_position and self.config.intraday and hour >= 15:
            self._close_position()

    def _rebuild_levels(self, *, is_long: bool) -> None:
        """Restore stop/target from the actual average entry, or exit if unknown."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        self._set_levels(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        self._running_position = True

    def _set_levels(self, side: OrderSide, entry_price: float) -> None:
        if side == OrderSide.BUY:
            self._stop_loss_level = entry_price * (1 - self.config.stop_loss_pct / 100)
            self._target_level = entry_price * (1 + self.config.target_pct / 100)
        else:
            self._stop_loss_level = entry_price * (1 + self.config.stop_loss_pct / 100)
            self._target_level = entry_price * (1 - self.config.target_pct / 100)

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

    def _update_indicators(self, bar: Bar) -> tuple[float, float, bool]:
        """Update both EMAs and return ``(short, long, initialized)``."""
        close = bar.close.as_double()
        self._short_ema.update_raw(close)
        self._long_ema.update_raw(close)
        if not (self._short_ema.initialized and self._long_ema.initialized):
            return 0.0, 0.0, False

        short_value = float(self._short_ema.value)
        long_value = float(self._long_ema.value)
        self._previous_short = short_value
        self._previous_long = long_value
        return short_value, long_value, True

    def _should_exit(self, bar: Bar, cross: int) -> bool:
        if self._stop_loss_level is None or self._target_level is None:
            return False
        reverse_cross = cross == -1 if self.config.long_only else cross == 1
        return reverse_cross or _price_exit_triggered(
            self.config.long_only,
            bar.low.as_double(),
            bar.high.as_double(),
            self._stop_loss_level,
            self._target_level,
        )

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

    def _open_position(self, side: OrderSide, entry_price: float) -> None:
        quantity = self._qty(entry_price)
        if quantity is None:
            return
        self._set_levels(side, entry_price)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._running_position = True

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

    def _close_position(self) -> None:
        self._running_position = False
        self._stop_loss_level = None
        self._target_level = None
        in_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        self._latch_exit(in_position)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._previous_short = None
        self._previous_long = None
        self._running_position = False
        self._stop_loss_level = None
        self._target_level = None
        self._exit_pending = False
