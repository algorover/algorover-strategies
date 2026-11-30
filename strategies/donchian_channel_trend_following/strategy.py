from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "donchian-channel-trend-following"


class DonchianChannelTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric and position controls in the FMZ source."""

    instrument_id: InstrumentId
    bar_type: BarType
    big_period: PositiveInt = 20
    small_period: PositiveInt = 10
    risk_percent: PositiveFloat = 0.5
    atr_multiplier: PositiveFloat = 2.0
    atr_period: PositiveInt = 20
    permit_long: bool = True
    permit_short: bool = True
    close_in_end: bool = True
    permit_stop: bool = True
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DonchianChannelTrendFollowing(Strategy):
    """Trade hourly close-based Donchian extremes with ATR risk sizing.

    The source includes the current close in both channels, so equality with the
    rolling extreme is intentional. Its trading window is always open, which
    makes ``close_in_end`` behaviorally inert while retaining the source option.

    Managed runtime contract: one netting position. The source ATR risk sizing
    (``risk_percent`` of capital divided by the ATR stop distance) is kept as a
    bounded ``strategy_size_multiplier`` in (0, 1] on the ``order_fraction``
    budget of ``initial_capital x leverage``; openings go through the shared
    capital-fraction decision with the Runtime exposure snapshot and never read
    the account balance. A reversal closes reduce-only first and opens only once
    ``on_position_closed`` proves the account flat with nothing pending (same
    bar only). Stop and channel exits cancel open orders and close reduce-only
    through a latch that repeats until actually flat with no pending orders.
    After a restart the ATR stop is rebuilt from the position's ``avg_px_open``;
    without a strategy position record, average price or ready ATR the position
    is latch-closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, bounded ATR risk
    multiplier, close-then-open reversal and exit latch.
    """

    def __init__(self, config: DonchianChannelTrendFollowingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=max(config.big_period, config.small_period))
        self._previous_close: float | None = None
        self._atr_value: float | None = None
        self._atr_seed: list[float] = []
        self._entry_price: float | None = None
        self._entry_quantity = None
        self._active_stop: float | None = None
        self._risk_usd: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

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
            self._consume_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        atr_before, big_high, big_low, small_high, small_low = self._consume_bar(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._restore_stop(is_long):
            return
        if atr_before is None or big_high is None or small_high is None:
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        if not is_long and not is_short:
            self._clear_position_state()

        # An existing protective stop has priority over end-of-bar channel signals.
        if is_long and self.config.permit_stop and self._active_stop is not None:
            if bar.low.as_double() <= self._active_stop:
                self._exit_position()
                return
        if is_short and self.config.permit_stop and self._active_stop is not None:
            if bar.high.as_double() >= self._active_stop:
                self._exit_position()
                return

        cross_up = close == big_high and close >= self.instrument.price_increment.as_double()
        cross_down = close == big_low and close >= self.instrument.price_increment.as_double()

        if is_long:
            if cross_down and self.config.permit_short:
                self._reverse(OrderSide.SELL, close, atr_before)
            elif close == small_low:
                self._exit_position()
            else:
                self._move_stop_to_break_even(close, is_long=True)
            return

        if is_short:
            if cross_up and self.config.permit_long:
                self._reverse(OrderSide.BUY, close, atr_before)
            elif close == small_high:
                self._exit_position()
            else:
                self._move_stop_to_break_even(close, is_long=False)
            return

        if cross_up and self.config.permit_long:
            self._enter(OrderSide.BUY, close, atr_before)
        elif cross_down and self.config.permit_short:
            self._enter(OrderSide.SELL, close, atr_before)

    def _consume_bar(
        self,
        bar: Bar,
    ) -> tuple[float | None, float | None, float | None, float | None, float | None]:
        """Update rolling state and return ATR[1] plus current close-channel bounds."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        atr_before = self._atr_value
        self._closes.append(close)

        big_ready = len(self._closes) >= self.config.big_period
        small_ready = len(self._closes) >= self.config.small_period
        big_values = list(self._closes)[-self.config.big_period :] if big_ready else []
        small_values = list(self._closes)[-self.config.small_period :] if small_ready else []
        self._update_atr(high, low, close)
        return (
            atr_before,
            max(big_values) if big_values else None,
            min(big_values) if big_values else None,
            max(small_values) if small_values else None,
            min(small_values) if small_values else None,
        )

    def _update_atr(self, high: float, low: float, close: float) -> None:
        """Apply Pine-compatible true range and Wilder RMA seeding."""
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if self._atr_value is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == self.config.atr_period:
                self._atr_value = sum(self._atr_seed) / self.config.atr_period
            return
        self._atr_value = (
            self._atr_value * (self.config.atr_period - 1) + true_range
        ) / self.config.atr_period

    def _enter(self, side: OrderSide, price: float, atr_value: float) -> None:
        config = self.config
        if atr_value <= 0.0:
            return
        quantity = self._quantity(
            price,
            self.risk_size_multiplier(
                price=price,
                atr_value=atr_value,
                risk_percent=float(config.risk_percent),
                atr_multiplier=float(config.atr_multiplier),
                order_fraction=float(config.order_fraction),
            ),
        )
        if quantity is None:
            return
        risk_usd = config.initial_capital * config.leverage * config.risk_percent / 100.0
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_price = price
        self._entry_quantity = quantity
        self._risk_usd = risk_usd
        if self.config.permit_stop:
            offset = self.config.atr_multiplier * atr_value
            self._active_stop = price - offset if side == OrderSide.BUY else price + offset

    def _reverse(self, side: OrderSide, price: float, atr_value: float) -> None:
        """Close the current net position; the opposite entry waits until actually flat."""
        self._deferred_entry = (side, price, atr_value)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_position_state()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_value = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price, atr_value)

    @staticmethod
    def risk_size_multiplier(
        *,
        price: float,
        atr_value: float,
        risk_percent: float,
        atr_multiplier: float,
        order_fraction: float,
    ) -> float:
        """Source ATR risk notional as a share of the order budget, bounded to (0, 1].

        Source quantity is ``capital x risk_percent / (atr_multiplier x ATR x point value)``,
        so its notional share of capital is ``risk_percent x price / (atr_multiplier x ATR)``.
        """
        share = risk_percent / 100.0 * price / (atr_multiplier * atr_value)
        return min(1.0, share / order_fraction)

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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

    def _move_stop_to_break_even(self, close: float, *, is_long: bool) -> None:
        if (
            not self.config.permit_stop
            or self._entry_price is None
            or self._entry_quantity is None
            or self._risk_usd is None
        ):
            return
        direction = 1.0 if is_long else -1.0
        quantity = self._entry_quantity.as_double()
        point_value = float(self.instrument.multiplier) if self.instrument is not None else 1.0
        open_profit = direction * (close - self._entry_price) * quantity * point_value
        if open_profit > self._risk_usd:
            self._active_stop = self._entry_price

    def _restore_stop(self, is_long: bool) -> bool:
        """Rebuild position state lost on restart from the cached average entry price.

        The stop is ``avg_px_open -/+ atr_multiplier x ATR`` (same maths as at entry,
        current ATR). A net position without this strategy's record, a usable average
        price or a ready ATR is latch-closed. Returns True when the latch was started.
        """
        if self._entry_price is not None and (
            self._active_stop is not None or not self.config.permit_stop
        ):
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        atr = self._atr_value
        if avg <= 0.0 or (self.config.permit_stop and (atr is None or atr <= 0.0)):
            self._exit_position()
            return True
        self._entry_price = avg
        self._entry_quantity = positions[0].quantity
        config = self.config
        self._risk_usd = config.initial_capital * config.leverage * config.risk_percent / 100.0
        if config.permit_stop:
            offset = config.atr_multiplier * atr
            self._active_stop = avg - offset if is_long else avg + offset
        return False

    def _exit_position(self) -> None:
        self._latch_exit()
        self._clear_position_state()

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

    def _clear_position_state(self) -> None:
        self._entry_price = None
        self._entry_quantity = None
        self._active_stop = None
        self._risk_usd = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._previous_close = None
        self._atr_value = None
        self._atr_seed.clear()
        self._clear_position_state()
