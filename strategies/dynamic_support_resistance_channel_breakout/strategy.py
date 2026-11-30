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
class BreakoutDecision:
    """Return the source entry direction for one closed bar."""

    side: int = 0


class PineEma:
    """Calculate a Pine-compatible EMA seeded with the first complete SMA."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the current EMA or None during warm-up."""
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        """Clear the accumulated seed and EMA value."""
        self._seed.clear()
        self.value = None


class SupportResistanceBreakoutState:
    """Reproduce confirmed Pine pivots, forward filling, and volume filtering."""

    def __init__(self, left_bars: int, right_bars: int, volume_threshold: float) -> None:
        if left_bars <= 0 or right_bars <= 0:
            raise ValueError("left_bars and right_bars must be positive")
        self.left_bars = left_bars
        self.right_bars = right_bars
        self.volume_threshold = volume_threshold
        # The extra bar preserves the source pivothigh(...)[1] confirmation delay.
        self._bars: deque[tuple[float, float]] = deque(maxlen=left_bars + right_bars + 2)
        self._short_volume_ema = PineEma(5)
        self._long_volume_ema = PineEma(10)
        self.resistance: float | None = None
        self.support: float | None = None

    def update(self, *, high: float, low: float, close: float, volume: float) -> BreakoutDecision:
        """Consume one closed bar and return side 1, -1, or 0."""
        del close  # The source strategy entries use the full bar range, not close crosses.
        self._bars.append((high, low))
        if len(self._bars) == self._bars.maxlen:
            values = tuple(self._bars)
            center_index = self.left_bars
            center_high, center_low = values[center_index]
            neighbors = values[:center_index] + values[center_index + 1 : -1]
            if all(center_high > item[0] for item in neighbors):
                self.resistance = center_high
            if all(center_low < item[1] for item in neighbors):
                self.support = center_low

        short_volume = self._short_volume_ema.update(volume)
        long_volume = self._long_volume_ema.update(volume)
        if short_volume is None or long_volume is None or long_volume == 0.0:
            return BreakoutDecision()
        oscillator = 100.0 * (short_volume - long_volume) / long_volume
        if oscillator <= self.volume_threshold:
            return BreakoutDecision()
        if self.resistance is not None and low > self.resistance:
            return BreakoutDecision(side=1)
        if self.support is not None and high < self.support:
            return BreakoutDecision(side=-1)
        return BreakoutDecision()

    def reset(self) -> None:
        """Clear all source-series history and forward-filled pivot levels."""
        self._bars.clear()
        self._short_volume_ema.reset()
        self._long_volume_ema.reset()
        self.resistance = None
        self.support = None


STRATEGY_SLUG = "dynamic-support-resistance-channel-breakout"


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


class DynamicSupportResistanceChannelBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 439205."""

    instrument_id: InstrumentId
    bar_type: BarType
    left_bars: PositiveInt = 15
    right_bars: PositiveInt = 15
    volume_threshold: float = 20.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6432
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.78


class DynamicSupportResistanceChannelBreakout(Strategy):
    """Trade full-bar breaks of delayed pivot levels with volume confirmation.

    Managed runtime contract: one netting position. The source reversed with one
    order of ``position + unit``; here the old side closes reduce-only first and the
    new side, sized by the shared capital-fraction decision against the Runtime
    exposure snapshot, opens only once flat with no working orders. A
    ``stop_loss_pct`` stop from the actual average fill, checked on completed bars,
    latches a reduce-only exit until flat with no pending orders.
    """

    def __init__(self, config: DynamicSupportResistanceChannelBreakoutConfig) -> None:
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
        self.source = SupportResistanceBreakoutState(
            config.left_bars,
            config.right_bars,
            config.volume_threshold,
        )
        self._exit_pending = False
        self._pending_entry: tuple[int, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        decision = self.source.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        if not allow_orders:
            return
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
        if decision.side == 0 or self._has_pending():
            return
        if decision.side == 1 and is_long:
            return
        if decision.side == -1 and is_short:
            return
        price = bar.close.as_double()
        if is_long or is_short:
            self._pending_entry = (decision.side, price)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._submit_entry(decision.side, price)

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
        self._submit_entry(*pending)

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

    def _submit_entry(self, side: int, price: float) -> None:
        """Submit one managed opening from flat."""
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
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
        self.source.reset()
        self._exit_pending = False
        self._pending_entry = None
