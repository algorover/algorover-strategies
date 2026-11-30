from __future__ import annotations

from collections import deque
from datetime import UTC, datetime, timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def bollinger_percent_b(values: list[float], multiplier: float) -> float | None:
    """Return percent-B for a complete RSI window, or None for a flat band."""
    if not values:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    deviation = multiplier * sqrt(variance)
    if deviation == 0.0:
        return None
    return (values[-1] - (mean - deviation)) / (2.0 * deviation)


def crossing_signal(previous: float | None, current: float | None) -> int:
    """Map Pine percent-B boundary crossings to long, short, or no signal."""
    if previous is None or current is None:
        return 0
    if current >= 0.0 and previous < 0.0:
        return 1
    if current <= 1.0 and previous > 1.0:
        return -1
    return 0


STRATEGY_SLUG = "rsi-trend-following-strategy"


class RsiTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    bollinger_length: PositiveInt = 50
    bollinger_multiplier: PositiveFloat = 1.618
    use_rsi: bool = True
    enable_long: bool = True
    enable_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    from_year: PositiveInt = 2018
    from_month: PositiveInt = 1
    from_day: PositiveInt = 1
    to_year: PositiveInt = 2100
    to_month: PositiveInt = 12
    to_day: PositiveInt = 31
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiTrendFollowingStrategy(Strategy):
    """Daily RSI percent-B trend follower ported from FMZ strategy 430252.

    A crossing above the lower band targets long exposure, while a crossing
    below the upper band targets short exposure. Positions reverse on the next
    opposite signal. The source has no stop-loss or take-profit orders.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open side reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders (the source reversed with one double-size order). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RsiTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._validate_date(config.from_year, config.from_month, config.from_day, "start")
        self._validate_date(config.to_year, config.to_month, config.to_day, "end")
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._indicator_values: deque[float] = deque(maxlen=int(config.bollinger_length))
        self._positive_flow: deque[float] = deque(maxlen=int(config.rsi_length))
        self._negative_flow: deque[float] = deque(maxlen=int(config.rsi_length))
        self._previous_source: float | None = None
        self._previous_percent_b: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @staticmethod
    def _validate_date(year: int, month: int, day: int, label: str) -> None:
        try:
            datetime(int(year), int(month), int(day), tzinfo=UTC)
        except ValueError as exc:
            raise ValueError(f"Invalid {label} date") from exc

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        previous = self._previous_percent_b
        current = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        if bar_time > self._end_time():
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            entry = self._avg_entry()
            if entry is None or self._loss_exit_hit(
                entry, bar.high.as_double(), bar.low.as_double(), is_long=is_long,
            ):
                self._exit_pending = True
        if self._exit_pending and self._latch_exit(in_position):
            return
        signal = crossing_signal(previous, current)
        if signal == 0:
            return
        if bar_time <= self._start_time() or self._has_pending():
            return

        if signal > 0 and self.config.enable_long:
            self._target_side(OrderSide.BUY, bar.close.as_double())
        elif signal < 0 and self.config.enable_short:
            self._target_side(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> float | None:
        source = bar.close.as_double()
        if self.config.use_rsi:
            self._rsi.update_raw(source)
            value = float(self._rsi.value) if self._rsi.initialized else None
        else:
            value = self._money_flow_value(source, bar.volume.as_double())
        if value is None:
            return None

        self._indicator_values.append(value)
        if len(self._indicator_values) < int(self.config.bollinger_length):
            return None
        percent_b = bollinger_percent_b(
            list(self._indicator_values),
            float(self.config.bollinger_multiplier),
        )
        self._previous_percent_b = percent_b
        return percent_b

    def _money_flow_value(self, source: float, volume: float) -> float | None:
        previous = self._previous_source
        self._previous_source = source
        if previous is None:
            return None
        change = source - previous
        self._positive_flow.append(volume * source if change > 0.0 else 0.0)
        self._negative_flow.append(volume * source if change < 0.0 else 0.0)
        if len(self._positive_flow) < int(self.config.rsi_length):
            return None
        positive = sum(self._positive_flow)
        negative = sum(self._negative_flow)
        total = positive + negative
        return 50.0 if total == 0.0 else 100.0 * positive / total

    def _target_side(self, side: OrderSide, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite side first; open only once actually flat.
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
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_exit_hit(self, entry: float, high: float, low: float, *, is_long: bool) -> bool:
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _start_time(self) -> datetime:
        return datetime(
            int(self.config.from_year),
            int(self.config.from_month),
            int(self.config.from_day),
            tzinfo=UTC,
        )

    def _end_time(self) -> datetime:
        return datetime(
            int(self.config.to_year),
            int(self.config.to_month),
            int(self.config.to_day),
            23,
            59,
            tzinfo=UTC,
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._indicator_values.clear()
        self._positive_flow.clear()
        self._negative_flow.clear()
        self._previous_source = None
        self._previous_percent_b = None
        self._exit_pending = False
        self._deferred_entry = None
