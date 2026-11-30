from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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


class WilderRma:
    """Calculate Pine Script RMA values after an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the current average when ready."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class DmiDpoSignalEngine:
    """Return source entry directions from completed OHLC bars."""

    def __init__(self, di_length: int, dpo_length: int, centered: bool) -> None:
        self.di_length = di_length
        self.dpo_length = dpo_length
        self.centered = centered
        self.bars_back = dpo_length // 2 + 1
        self.true_range = WilderRma(di_length)
        self.plus_movement = WilderRma(di_length)
        self.minus_movement = WilderRma(di_length)
        self.close_window: deque[float] = deque(maxlen=dpo_length)
        self.close_history: deque[float] = deque(maxlen=self.bars_back + 1)
        self.average_history: deque[float | None] = deque(maxlen=self.bars_back + 1)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.previous_plus: float | None = None
        self.previous_minus: float | None = None
        self.last_plus = 0.0
        self.last_minus = 0.0

    def update(self, high: float, low: float, close: float) -> str | None:
        """Return LONG, SHORT, or None after one completed source bar."""
        dpo = self._update_dpo(close)
        if self.previous_close is None:
            self.previous_high = high
            self.previous_low = low
            self.previous_close = close
            return None

        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        up = high - self.previous_high  # type: ignore[operator]
        down = self.previous_low - low  # type: ignore[operator]
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        if smoothed_range != 0.0:
            self.last_plus = 100.0 * smoothed_plus / smoothed_range
            self.last_minus = 100.0 * smoothed_minus / smoothed_range
        plus = self.last_plus
        minus = self.last_minus
        crossed_up = (
            self.previous_plus is not None
            and self.previous_minus is not None
            and plus > minus
            and self.previous_plus <= self.previous_minus
        )
        crossed_down = (
            self.previous_plus is not None
            and self.previous_minus is not None
            and plus < minus
            and self.previous_plus >= self.previous_minus
        )
        self.previous_plus = plus
        self.previous_minus = minus
        if crossed_up and dpo is not None and dpo > 0.0:
            return "LONG"
        if crossed_down and dpo is not None and dpo < 0.0:
            return "SHORT"
        return None

    def _update_dpo(self, close: float) -> float | None:
        """Calculate the source DPO without using future bars."""
        self.close_window.append(close)
        self.close_history.append(close)
        average = None
        if len(self.close_window) == self.dpo_length:
            average = sum(self.close_window) / self.dpo_length
        self.average_history.append(average)
        if self.centered:
            if average is None or len(self.close_history) <= self.bars_back:
                return None
            return self.close_history[0] - average
        if len(self.average_history) <= self.bars_back:
            return None
        lagged_average = self.average_history[0]
        if lagged_average is None:
            return None
        return close - lagged_average


STRATEGY_SLUG = "dmi-dpo-guard-strategy"


def stop_loss_hit(is_long: bool, average_price: float, high: float, low: float, stop_loss_pct: float) -> bool:
    """Return whether the completed bar reached the percent stop from the actual average fill."""
    # Compare scaled by 100 so an exact boundary touch is not lost to float rounding.
    if is_long:
        return low * 100.0 <= average_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= average_price * (100.0 + stop_loss_pct)


class DmiDpoGuardStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 437692 DMI and DPO strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    di_length: PositiveInt = 34
    dpo_length: PositiveInt = 34
    centered: bool = False
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0006
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0015
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 60


class DmiDpoGuardStrategy(Strategy):
    """Bar-based migration of FMZ strategy 437692.

    Reversals stay close-then-open on the same signal bar: the old position is
    closed reduce-only and the new target is sized with the Runtime snapshot,
    which still counts the not-yet-flat opposite position as gross exposure.
    """

    def __init__(self, config: DmiDpoGuardStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source one-day timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = DmiDpoSignalEngine(config.di_length, config.dpo_length, config.centered)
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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        direction = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._risk_exit_required(bar, is_long, is_short):
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if self._has_pending_orders():
                return
            self._exit_pending = False
        if direction is None or self._has_pending_orders():
            return
        if (direction == "LONG" and is_long) or (direction == "SHORT" and is_short):
            return
        if is_long or is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_entry(direction, bar.close.as_double())

    def _risk_exit_required(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        """Return whether the percent stop from the actual average fill was reached."""
        if not is_long and not is_short:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return True
        return stop_loss_hit(
            is_long,
            float(positions[0].avg_px_open),
            bar.high.as_double(),
            bar.low.as_double(),
            float(self.config.stop_loss_pct),
        )

    def _update_signal(self, bar: Bar) -> str | None:
        """Update indicators and return the entry direction for this bar."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, direction: str, price: float) -> None:
        """Submit a managed market entry in the source signal direction."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.signals = DmiDpoSignalEngine(
            self.config.di_length,
            self.config.dpo_length,
            self.config.centered,
        )
