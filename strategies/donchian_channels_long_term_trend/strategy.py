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
class DonchianLevels:
    """Channel levels calculated exclusively from bars before the signal bar."""

    upper: float
    lower: float
    middle: float


class DonchianChannelState:
    """Maintain the prior-bar windows used by the PineScript source."""

    def __init__(self, channel_length: int, middleband_mode: str) -> None:
        if channel_length <= 0:
            raise ValueError("channel_length must be positive")
        if middleband_mode not in {"regular", "double"}:
            raise ValueError("middleband_mode must be regular or double")
        self.channel_length = channel_length
        self.middleband_length = channel_length * (2 if middleband_mode == "double" else 1)
        self._ranges: deque[tuple[float, float]] = deque(maxlen=self.middleband_length)

    def update(self, *, high: float, low: float) -> DonchianLevels | None:
        """Return prior-bar levels, then add the current bar for the next signal."""
        levels = self._levels()
        self._ranges.append((high, low))
        return levels

    def _levels(self) -> DonchianLevels | None:
        if len(self._ranges) < self.middleband_length:
            return None
        channel_ranges = tuple(self._ranges)[-self.channel_length :]
        middle_ranges = tuple(self._ranges)[-self.middleband_length :]
        upper = max(item[0] for item in channel_ranges)
        lower = min(item[1] for item in channel_ranges)
        middle_high = max(item[0] for item in middle_ranges)
        middle_low = min(item[1] for item in middle_ranges)
        return DonchianLevels(upper=upper, lower=lower, middle=(middle_high + middle_low) / 2.0)

    def reset(self) -> None:
        """Clear all prior-bar channel history."""
        self._ranges.clear()


STRATEGY_SLUG = "donchian-channels-long-term-trend"


class DonchianChannelsLongTermTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 438810."""

    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 20
    middleband_mode: str = "double"
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.076


class DonchianChannelsLongTermTrend(Strategy):
    """Trade prior-bar Donchian breakouts and exit at the prior-bar midpoint.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot (the
    source fixed ``order_quantity`` of 1 HYPE becomes ``order_fraction``) and are
    taken only when flat with no pending orders. A breakout through the opposite
    channel closes the position reduce-only first and opens the new side only
    once ``on_position_closed`` proves the account flat with nothing pending
    (same bar only). The source midpoint exit is kept; it cancels open orders
    and closes reduce-only through a latch that repeats until actually flat with
    no pending orders, with no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, midpoint exit latch.
    """

    def __init__(self, config: DonchianChannelsLongTermTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.channel = DonchianChannelState(config.channel_length, config.middleband_mode)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        levels = self.channel.update(high=bar.high.as_double(), low=bar.low.as_double())
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if levels is None:
            return
        close = bar.close.as_double()
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)

        if is_long:
            if close < levels.lower:
                self._reverse(OrderSide.SELL, close)
            elif close < levels.middle:
                self._latch_exit()
            return

        if is_short:
            if close > levels.upper:
                self._reverse(OrderSide.BUY, close)
            elif close > levels.middle:
                self._latch_exit()
            return

        if self._has_pending():
            return
        if close > levels.upper:
            self._submit_entry(OrderSide.BUY, close)
        elif close < levels.lower:
            self._submit_entry(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the open side; the opposite entry waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._submit_entry(side, price)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit a market entry sized by the shared managed decision."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.channel.reset()
        self._exit_pending = False
        self._deferred_entry = None
