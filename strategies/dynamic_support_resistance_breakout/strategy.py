from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class BreakoutSignal:
    """Return structure for a completed bar evaluation."""

    enter_long: bool
    enter_short: bool
    stop_price: float | None


class DynamicBreakoutSignalState:
    """Track confirmed pivots, the trend average, and two-bar confirmations."""

    def __init__(self, pivot_length: int, moving_average_length: int) -> None:
        if pivot_length <= 0:
            raise ValueError("pivot_length must be positive")
        if moving_average_length <= 0:
            raise ValueError("moving_average_length must be positive")
        self.pivot_length = pivot_length
        self.moving_average_length = moving_average_length
        self.reset()

    def reset(self) -> None:
        pivot_window = self.pivot_length * 2 + 1
        self._bars: deque[tuple[float, float, float, float]] = deque(
            maxlen=pivot_window,
        )
        self._closes: deque[float] = deque(maxlen=self.moving_average_length)
        self._resistance_level: float | None = None
        self._support_level: float | None = None

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
        *,
        is_flat: bool = True,
    ) -> BreakoutSignal:
        """Consume one completed bar and return the source entry signal."""
        previous = self._bars[-1] if self._bars else None
        self._bars.append((open_price, high, low, close))
        self._closes.append(close)
        self._update_confirmed_pivots()

        if previous is None or len(self._closes) < self.moving_average_length:
            return BreakoutSignal(False, False, None)

        previous_open, previous_high, previous_low, previous_close = previous
        moving_average = sum(self._closes) / self.moving_average_length
        breakout_up = (
            self._resistance_level is not None
            and previous_close > self._resistance_level
            and previous_open < self._resistance_level
        )
        breakout_down = (
            self._support_level is not None
            and previous_close < self._support_level
            and previous_open > self._support_level
        )
        enter_long = breakout_up and close > previous_close and close > moving_average and is_flat
        enter_short = breakout_down and close < previous_close and close < moving_average and is_flat
        stop_price = previous_low if enter_long else previous_high if enter_short else None
        return BreakoutSignal(enter_long, enter_short, stop_price)

    def _update_confirmed_pivots(self) -> None:
        """Update levels when the centered pivot has both right-side bars."""
        if len(self._bars) < self._bars.maxlen:
            return
        bars = list(self._bars)
        center_index = self.pivot_length
        center_high = bars[center_index][1]
        center_low = bars[center_index][2]
        if center_high == max(bar[1] for bar in bars):
            self._resistance_level = center_high
        if center_low == min(bar[2] for bar in bars):
            self._support_level = center_low


STRATEGY_SLUG = "dynamic-support-resistance-breakout"


def risk_size_multiplier(
    *,
    entry_price: float,
    risk_per_unit: float,
    risk_percent: float,
    order_fraction: float,
    max_size_multiplier: float,
) -> float:
    """Return the bounded source fixed-risk scale on the managed order budget.

    The FMZ source sizes ``risk_capital * risk_percent / risk_per_unit`` units, i.e. a
    notional of ``risk_percent / (risk_per_unit / entry_price)`` times the risk capital.
    With ``initial_capital`` as that capital the multiplier on
    ``initial_capital * leverage * order_fraction`` is this ratio divided by
    ``order_fraction``, capped at ``max_size_multiplier`` (0 when undefined).
    """
    if min(entry_price, risk_per_unit, risk_percent, order_fraction) <= 0.0:
        return 0.0
    coefficient = risk_percent * entry_price / risk_per_unit / order_fraction
    return min(coefficient, max_size_multiplier)


class DynamicSupportResistanceBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    pivot_length: PositiveInt = 5
    zone_offset_percent: PositiveFloat = 0.1
    moving_average_length: PositiveInt = 200
    risk_percent: PositiveFloat = 0.01
    reward_risk_ratio: PositiveFloat = 2.0
    max_size_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicSupportResistanceBreakout(Strategy):
    """Trade confirmed pivot breakouts with fixed-risk bracket orders.

    Managed runtime contract: one netting position opened only when flat with no
    working orders. The bracket parent is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot; the source fixed-risk quantity
    becomes a ``strategy_size_multiplier`` bounded by ``max_size_multiplier``. The
    bracket stop-loss and take-profit children are reduce-only and use the entry
    quantity; shutdown closes the actual position reduce-only. On every completed bar
    an open position without a working reduce-only stop (e.g. lost across a restart) or
    without a strategy record is closed through a reduce-only exit latch, no entry.
    """

    def __init__(self, config: DynamicSupportResistanceBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.risk_percent >= 1.0:
            raise ValueError("risk_percent must be below 1")
        if config.order_fraction * config.max_size_multiplier > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_size_multiplier exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_state = DynamicBreakoutSignalState(
            config.pivot_length,
            config.moving_average_length,
        )
        self._exit_pending = False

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
            self._update_signal(data, is_flat=True)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        is_flat = self.portfolio.is_flat(self.config.instrument_id)
        signal = self._update_signal(bar, is_flat=is_flat)
        # Restart safety: the swing-level stop has no preset distance, so a position whose
        # resting reduce-only stop is gone (or that has no strategy record) is latch-closed.
        if self._exit_pending or (not is_flat and not self._stop_protected()):
            if self._latch_exit():
                return
            is_flat = True
        if not is_flat or signal.stop_price is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        entry_price = bar.close.as_double()
        if signal.enter_long:
            self._submit_bracket(OrderSide.BUY, entry_price, signal.stop_price)
        elif signal.enter_short:
            self._submit_bracket(OrderSide.SELL, entry_price, signal.stop_price)

    def _stop_protected(self) -> bool:
        """Return True when this strategy's position has a working reduce-only stop."""
        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        if not positions:
            return False
        closing_side = OrderSide.SELL if positions[0].is_long else OrderSide.BUY
        working = [
            *self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id),
            *self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id),
        ]
        return any(
            order.is_reduce_only
            and order.side == closing_side
            and order.order_type in (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)
            for order in working
        )

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id) or (
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ):
            return True
        self._exit_pending = False
        return False

    def _update_signal(self, bar: Bar, *, is_flat: bool) -> BreakoutSignal:
        return self.signal_state.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            is_flat=is_flat,
        )

    def _submit_bracket(self, side: OrderSide, entry_price: float, stop_price: float) -> None:
        """Submit a market entry with the source stop and two-to-one target."""
        assert self.instrument is not None
        risk_per_unit = (
            entry_price - stop_price
            if side == OrderSide.BUY
            else stop_price - entry_price
        )
        if risk_per_unit <= 0.0:
            return

        size_multiplier = risk_size_multiplier(
            entry_price=entry_price,
            risk_per_unit=risk_per_unit,
            risk_percent=float(self.config.risk_percent),
            order_fraction=float(self.config.order_fraction),
            max_size_multiplier=float(self.config.max_size_multiplier),
        )
        if size_multiplier <= 0.0:
            return
        target_value = (
            entry_price + risk_per_unit * self.config.reward_risk_ratio
            if side == OrderSide.BUY
            else entry_price - risk_per_unit * self.config.reward_risk_ratio
        )
        try:
            stop_trigger = self.instrument.make_price(stop_price)
            target_price = self.instrument.make_price(target_value)
        except ValueError:
            self.log.warning("Calculated bracket prices are outside instrument limits")
            return
        quantity = self._qty(entry_price, size_multiplier)
        if quantity is None:
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=target_price,
            tp_post_only=False,
            sl_trigger_price=stop_trigger,
        )

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        assert self.instrument is not None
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
                strategy_size_multiplier=size_multiplier,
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
                "strategy_size_multiplier": size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
        self._exit_pending = False
