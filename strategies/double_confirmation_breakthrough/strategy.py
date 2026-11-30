from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(
    previous_value: float,
    previous_level: float,
    value: float,
    level: float,
) -> bool:
    """Match Pine crossover when both the value and level are series."""
    return value > level and previous_value <= previous_level


def crossed_under(
    previous_value: float,
    previous_level: float,
    value: float,
    level: float,
) -> bool:
    """Match Pine crossunder when both the value and level are series."""
    return value < level and previous_value >= previous_level


def source_exit_levels(
    close: float,
    average_entry_price: float,
    risk_reward_ratio: float,
) -> tuple[float, float]:
    """Return the source stop and limit formulas without correcting their direction."""
    risk = close - average_entry_price
    stop_loss = close - risk / risk_reward_ratio
    target_profit = close + risk * risk_reward_ratio
    return stop_loss, target_profit


STRATEGY_SLUG = "double-confirmation-breakthrough"


class DoubleConfirmationBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 10
    slow_ema_period: PositiveInt = 30
    risk_reward_ratio: PositiveFloat = 4.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class DoubleConfirmationBreakthrough(Strategy):
    """Previous-day breakout with EMA confirmation and source-defined exits.

    FMZ 443229 runs on daily bars. A cross below the previous daily low enters
    long only when the fast EMA is above the slow EMA. A cross above the
    previous daily high enters short only when the fast EMA is below the slow
    EMA. The unusual signal directions and identical long/short exit formulas
    are intentional source behavior.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (``order_fraction`` replaces the old balance-based
    ``notional_fraction``). An opposite signal closes the open position reduce-only
    first and defers the new side until ``on_position_closed`` proves the account flat
    with no pending orders. Because the source stop/target formulas are not
    direction-corrected, an added ``stop_loss_pct`` loss exit closes reduce-only when
    a completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DoubleConfirmationBreakthroughConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._previous_close: float | None = None
        self._last_high: float | None = None
        self._last_low: float | None = None
        self._older_high: float | None = None
        self._older_low: float | None = None
        self._entry_price: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        instrument_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        # The source exit levels come from earlier bars; updating EMAs first is neutral.
        signals = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._risk_guard(high, low):
            return

        if (is_long or is_short) and self._exit_hit(high, low, is_long):
            self.close_all_positions(instrument_id, reduce_only=True)
            self._clear_exit()

        if signals is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if signals["long"] and not is_long:
            self._clear_exit()
            self._entry_price = close
            self._open_when_flat(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            self._clear_exit()
            self._entry_price = close
            self._open_when_flat(OrderSide.SELL, close)
        elif is_long or is_short:
            self._set_exit(close, self._entry_price or close)

    def _advance(self, bar: Bar) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)

        signals: dict[str, bool] | None = None
        levels_ready = (
            self._previous_close is not None
            and self._last_high is not None
            and self._last_low is not None
            and self._older_high is not None
            and self._older_low is not None
        )
        if levels_ready and self._fast_ema.initialized and self._slow_ema.initialized:
            assert self._previous_close is not None
            assert self._last_high is not None
            assert self._last_low is not None
            assert self._older_high is not None
            assert self._older_low is not None
            below_previous_low = crossed_under(
                self._previous_close,
                self._older_low,
                close,
                self._last_low,
            )
            above_previous_high = crossed_over(
                self._previous_close,
                self._older_high,
                close,
                self._last_high,
            )
            fast = float(self._fast_ema.value)
            slow = float(self._slow_ema.value)
            signals = {
                "long": below_previous_low and fast > slow,
                "short": above_previous_high and fast < slow,
            }

        self._previous_close = close
        self._older_high = self._last_high
        self._older_low = self._last_low
        self._last_high = high
        self._last_low = low
        return signals

    def _set_exit(self, close: float, average_entry_price: float) -> None:
        self._stop_price, self._target_price = source_exit_levels(
            close,
            average_entry_price,
            float(self.config.risk_reward_ratio),
        )

    def _exit_hit(self, high: float, low: float, long: bool) -> bool:
        if self._stop_price is None or self._target_price is None:
            return False
        if long:
            return low <= self._stop_price or high >= self._target_price
        return high >= self._stop_price or low <= self._target_price

    def _clear_exit(self) -> None:
        self._entry_price = None
        self._stop_price = None
        self._target_price = None

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _risk_guard(self, high: float, low: float) -> bool:
        """Apply the loss exit and exit latch; True while an exit is still in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open_when_flat(self, side: OrderSide, price: float) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, price)
            return
        self._deferred_entry = (side, price)
        if not self._has_pending():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._previous_close = None
        self._last_high = None
        self._last_low = None
        self._older_high = None
        self._older_low = None
        self._clear_exit()
        self._exit_pending = False
        self._deferred_entry = None
