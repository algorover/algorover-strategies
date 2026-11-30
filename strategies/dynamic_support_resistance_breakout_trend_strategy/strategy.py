from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class DynamicSupportResistanceSignal:
    """Return the persistent trend and order actions for one completed bar."""

    trend: int
    enter_long: bool
    enter_short: bool
    close_long: bool
    close_short: bool


class DynamicSupportResistanceSignalState:
    """Track the source strategy's confirmed pivots and dynamic levels."""

    def __init__(self, length: int = 21) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.reset()

    def reset(self) -> None:
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._high_flags: deque[int] = deque(maxlen=self.length)
        self._low_flags: deque[int] = deque(maxlen=self.length)
        self._high_values: deque[float] = deque(maxlen=self.length)
        self._low_values: deque[float] = deque(maxlen=self.length)
        self._low_center: float | None = None
        self._low_resistance: float | None = None
        self._high_center: float | None = None
        self._high_support: float | None = None
        self._trend = 0
        self._bars_seen = 0

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> DynamicSupportResistanceSignal:
        """Update rolling state and return actions derived from the completed bar."""
        high_flag = 0
        low_flag = 0
        high_value = 0.0
        low_value = 0.0

        # Pine indices five through one exclude the current bar from pivot confirmation.
        if self._bars_seen > 5 and len(self._highs) == 5:
            if (
                self._highs[0] < self._highs[1] < self._highs[2]
                and self._highs[2] > self._highs[3] > self._highs[4]
            ):
                high_flag = 1
                high_value = self._highs[2]
            if (
                self._lows[0] > self._lows[1] > self._lows[2]
                and self._lows[2] < self._lows[3] < self._lows[4]
            ):
                low_flag = 1
                low_value = self._lows[2]

        self._high_flags.append(high_flag)
        self._low_flags.append(low_flag)
        self._high_values.append(high_value)
        self._low_values.append(low_value)

        spread = 0.0
        if len(self._high_flags) == self.length:
            high_count = sum(self._high_flags)
            low_count = sum(self._low_flags)
            if high_count > 0 and low_count > 0:
                spread = abs(
                    sum(self._high_values) / high_count
                    - sum(self._low_values) / low_count
                )

        if low_flag and spread > 0.0:
            self._low_center = low_value
            self._low_resistance = low_value + spread
        if high_flag and spread > 0.0:
            self._high_center = high_value
            self._high_support = high_value - spread

        if self._low_resistance is not None and self._high_support is not None:
            if close > self._low_resistance and close > self._high_support:
                self._trend = 1
            elif close < self._low_resistance and close < self._high_support:
                self._trend = -1

        enter_long = (
            self._trend == 1
            and self._high_center is not None
            and close > self._high_center
        )
        enter_short = (
            self._trend == -1
            and self._low_center is not None
            and close < self._low_center
        )
        signal = DynamicSupportResistanceSignal(
            trend=self._trend,
            enter_long=enter_long,
            enter_short=enter_short,
            close_long=self._trend == -1,
            close_short=self._trend == 1,
        )

        self._highs.append(high)
        self._lows.append(low)
        self._bars_seen += 1
        return signal


STRATEGY_SLUG = "dynamic-support-resistance-breakout-trend-strategy"


def _stop_hit(
    *, is_long: bool, avg_entry_price: float | None, low: float, high: float, stop_loss_pct: float,
) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so a bar exactly at the boundary is not missed by rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicSupportResistanceBreakoutTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure dynamic support and resistance breakout trading."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicSupportResistanceBreakoutTrend(Strategy):
    """Trade both directions when price breaks the persistent dynamic levels.

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal closes
    reduce-only first and opens the opposite side only once flat with no working
    orders. A ``stop_loss_pct`` stop from the actual average fill, checked on
    completed bars, latches a reduce-only exit until flat with no pending orders.
    """

    def __init__(self, config: DynamicSupportResistanceBreakoutTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_state = DynamicSupportResistanceSignalState(config.length)
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_signal(bar)
        # A reversal that could not open before this bar is stale; this bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or self._stop_required(bar, is_long, is_short):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if is_long or is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if self._has_pending():
            return

        price = bar.close.as_double()
        if (is_long and signal.close_long) or (is_short and signal.close_short):
            # The source permits an opposite entry on the same bar; it opens only
            # after the reduce-only close has left the account flat.
            if signal.enter_long and not is_long:
                self._pending_entry = (OrderSide.BUY, price)
            elif signal.enter_short and not is_short:
                self._pending_entry = (OrderSide.SELL, price)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if is_long or is_short:
            return
        if signal.enter_long:
            self._enter(OrderSide.BUY, price)
        elif signal.enter_short:
            self._enter(OrderSide.SELL, price)

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _stop_required(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(
            is_long=is_long,
            avg_entry_price=avg,
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _update_signal(self, bar: Bar) -> DynamicSupportResistanceSignal:
        return self.signal_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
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

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
        self._exit_pending = False
        self._pending_entry = None
