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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-volatility-difference-filter"


def stop_hit(
    *, is_long: bool, avg_entry_price: float | None, high: float, low: float, stop_loss_pct: float,
) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not missed by float rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DualEmaVolatilityDifferenceFilterConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    s1_period: PositiveInt = 100
    take_profit_percent: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class DualEmaVolatilityDifferenceFilter(Strategy):
    """Dual EMA trend entries filtered by an asymmetric range-change oscillator.

    The FMZ source evaluates conditions on one bar and executes them on the next
    bar. The strategy therefore stores each complete signal set for one bar
    before acting. The source defines S2 as ten times S1 and uses hourly bars.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the
    source ``allocation_percent`` 10 maps to ``order_fraction`` 0.1 at 1x). A
    reversal closes the opposite side reduce-only first and opens only once
    the strategy is flat with no working orders. The source has no loss exit,
    so a ``stop_loss_pct`` stop from the actual average fill, checked on
    completed bars, latches reduce-only closes until flat with no orders.
    """

    def __init__(self, config: DualEmaVolatilityDifferenceFilterConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._s1 = int(config.s1_period)
        self._s2 = 10 * self._s1
        self._ma1 = ExponentialMovingAverage(self._s2)
        self._ma2 = ExponentialMovingAverage(self._s1)
        self._ma_change2 = ExponentialMovingAverage(self._s1)
        self._change_window: deque[float] = deque(maxlen=self._s1)
        self._bar_count = 0
        self._previous_close: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._next_long_entry = False
        self._next_short_entry = False
        self._next_long_exit = False
        self._next_short_exit = False
        self._long_entry_price: float | None = None
        self._short_entry_price: float | None = None

    @staticmethod
    def volatility_difference(
        high: float,
        low: float,
        previous_high: float,
        previous_low: float,
        s1_period: int,
    ) -> float:
        """Return DBL minus KBL for one bar using the FMZ range comparison."""
        current_sum = high + low
        previous_sum = previous_high + previous_low
        upward = 0.0
        downward = 0.0
        range_change = max(abs(high - previous_high), abs(low - previous_low))
        if current_sum > previous_sum:
            upward = range_change
        elif current_sum < previous_sum:
            downward = range_change
        denominator = upward + downward + 2.0 * s1_period
        return (upward - downward) / denominator

    @staticmethod
    def profit_exit_signals(
        previous_close: float,
        ma1: float,
        long_entry_price: float | None,
        short_entry_price: float | None,
        take_profit_percent: float,
    ) -> tuple[bool, bool]:
        """Return delayed long and short exit conditions from the FMZ source."""
        profit_multiplier = take_profit_percent / 100.0
        long_exit = bool(
            long_entry_price is not None
            and previous_close < ma1
            and previous_close > long_entry_price * (1.0 + profit_multiplier)
        )
        short_exit = bool(
            short_entry_price is not None
            and previous_close > ma1
            and previous_close < short_entry_price * (1.0 - profit_multiplier)
        )
        return long_exit, short_exit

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        actions = self._advance(bar, trade=True)
        # A reversal that could not open before this bar is stale; this bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or ((is_long or is_short) and self._stop_required(bar, is_long)):
            self._exit_pending = True
            self._long_entry_price = None
            self._short_entry_price = None
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if actions is None or self._has_pending():
            return

        long_entry, short_entry, long_exit, short_exit = actions
        close = bar.close.as_double()

        if long_entry and not is_long:
            if is_short:
                self._short_entry_price = None
                self._reverse(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
            return
        if short_entry and not is_short:
            if is_long:
                self._long_entry_price = None
                self._reverse(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)
            return
        if long_exit and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._long_entry_price = None
        elif short_exit and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._short_entry_price = None

    def _stop_required(self, bar: Bar, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_hit(
            is_long=is_long,
            avg_entry_price=avg,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Open one side and keep the source's signal-close entry reference for exits."""
        if self._enter(side, price):
            if side == OrderSide.BUY:
                self._long_entry_price = price
            else:
                self._short_entry_price = price

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; open only after flat with no orders."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._open(*pending)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        actions = (
            self._next_long_entry,
            self._next_short_entry,
            self._next_long_exit,
            self._next_short_exit,
        )
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._bar_count += 1

        if self._previous_close is None:
            self._store_previous_bar(high, low, close)
            return actions if trade else None

        assert self._previous_high is not None
        assert self._previous_low is not None
        self._ma1.update_raw(self._previous_close)
        self._ma2.update_raw(float(self._ma1.value))
        change = self.volatility_difference(
            high,
            low,
            self._previous_high,
            self._previous_low,
            self._s1,
        )
        self._change_window.append(change)
        ma_change: float | None = None
        if len(self._change_window) == self._s1:
            ma_change = sum(self._change_window) / self._s1
            self._ma_change2.update_raw(ma_change)

        indicators_ready = (
            self._bar_count > self._s2
            and self._ma1.initialized
            and self._ma2.initialized
            and ma_change is not None
            and self._ma_change2.initialized
        )
        ma1 = float(self._ma1.value)
        ma2 = float(self._ma2.value)
        ma_change2 = float(self._ma_change2.value)
        self._next_long_entry = bool(
            indicators_ready
            and self._previous_close > ma1
            and ma1 > ma2
            and change > 0.0
            and ma_change > ma_change2
        )
        self._next_short_entry = bool(
            indicators_ready
            and self._previous_close < ma1
            and ma1 < ma2
            and change < 0.0
            and ma_change < ma_change2
        )
        self._next_long_exit, self._next_short_exit = self.profit_exit_signals(
            self._previous_close,
            ma1,
            self._long_entry_price,
            self._short_entry_price,
            float(self.config.take_profit_percent),
        )
        self._store_previous_bar(high, low, close)
        return actions if trade else None

    def _store_previous_bar(self, high: float, low: float, close: float) -> None:
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float) -> Quantity | None:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ma1.reset()
        self._ma2.reset()
        self._ma_change2.reset()
        self._change_window.clear()
        self._bar_count = 0
        self._previous_close = None
        self._previous_high = None
        self._previous_low = None
        self._next_long_entry = False
        self._next_short_entry = False
        self._next_long_exit = False
        self._next_short_exit = False
        self._long_entry_price = None
        self._short_entry_price = None
        self._exit_pending = False
        self._pending_entry = None
