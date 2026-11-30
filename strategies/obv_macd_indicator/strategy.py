from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "obv-macd-indicator"


def pivot_action(pivot_high: bool, pivot_low: bool, position: str) -> str | None:
    """Return the target-side action from the FMZ pivot entry rules."""
    if pivot_high and position != "LONG":
        return "ENTER_LONG"
    if not pivot_high and pivot_low and position != "SHORT":
        return "ENTER_SHORT"
    return None


def _population_std(values: deque[float]) -> float:
    """Return population standard deviation, matching PineScript stdev."""
    mean = sum(values) / len(values)
    return sqrt(sum((value - mean) ** 2 for value in values) / len(values))


class _Ema:
    """Calculate a PineScript-style EMA seeded by the first available value."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _ObvMacd:
    """Maintain the source indicator state and return pivot flags per closed bar."""

    def __init__(
        self,
        obv_length: int,
        ma_length: int,
        slow_length: int,
        regression_length: int,
        pivot_period: int,
    ) -> None:
        self.regression_length = regression_length
        self.pivot_period = pivot_period
        self.previous_close: float | None = None
        self.obv = 0.0
        self.obv_values: deque[float] = deque(maxlen=14)
        self.price_ranges: deque[float] = deque(maxlen=28)
        self.obv_residuals: deque[float] = deque(maxlen=28)
        self.obv_ema = _Ema(obv_length)
        self.ma_first = _Ema(ma_length)
        self.ma_second = _Ema(ma_length)
        self.slow_ema = _Ema(slow_length)
        self.macd_values: deque[float] = deque(maxlen=regression_length)
        self.upper_values: deque[float] = deque(maxlen=pivot_period)
        self.max_upper_history: deque[float] = deque(maxlen=4)
        self.min_lower_history: deque[float] = deque(maxlen=4)
        self.max_close: float | None = None
        self.max_upper: float | None = None
        self.min_close: float | None = None
        self.min_lower: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> tuple[bool, bool]:
        """Update one closed bar and return ``(pivot_high, pivot_low)``."""
        self.price_ranges.append(high - low)
        self.slow_ema.update(close)
        if self.previous_close is None:
            self.previous_close = close
            return False, False
        direction = 1.0 if close > self.previous_close else -1.0 if close < self.previous_close else 0.0
        self.obv += direction * volume
        self.previous_close = close
        self.obv_values.append(self.obv)

        if len(self.obv_values) < 14 or len(self.price_ranges) < 28:
            return False, False
        smooth = sum(self.obv_values) / 14
        self.obv_residuals.append(self.obv - smooth)
        if len(self.obv_residuals) < 28:
            return False, False

        volume_spread = _population_std(self.obv_residuals)
        if volume_spread == 0.0:
            return False, False
        price_spread = _population_std(self.price_ranges)
        shadow = (self.obv - smooth) / volume_spread * price_spread
        out = high + shadow if shadow > 0.0 else low + shadow
        source = self.obv_ema.update(out)
        first_ma = self.ma_first.update(source)
        second_ma = self.ma_second.update(first_ma)
        dema = 2.0 * first_ma - second_ma
        assert self.slow_ema.value is not None
        self.macd_values.append(dema - self.slow_ema.value)
        if len(self.macd_values) < self.regression_length:
            return False, False

        regression = self._regression_value()
        return self._pivot_flags(regression, close)

    def _regression_value(self) -> float:
        values = list(self.macd_values)
        x_values = [float(index + 2) for index in range(self.regression_length)]
        sum_x = sum(x_values)
        sum_y = sum(values)
        sum_x_squared = sum(value * value for value in x_values)
        sum_xy = sum(x * y for x, y in zip(x_values, values))
        denominator = self.regression_length * sum_x_squared - sum_x * sum_x
        slope = (self.regression_length * sum_xy - sum_x * sum_y) / denominator
        average = sum_y / self.regression_length
        intercept = average - slope * sum_x / self.regression_length + slope
        return intercept + slope * self.regression_length

    def _pivot_flags(self, value: float, close: float) -> tuple[bool, bool]:
        self.upper_values.append(value)
        is_highest = value >= max(self.upper_values)
        is_lowest = value <= min(self.upper_values)
        if is_highest or self.max_upper is None:
            self.max_close = close
            self.max_upper = value
        if is_lowest or self.min_lower is None:
            self.min_close = close
            self.min_lower = value

        assert self.max_close is not None and self.max_upper is not None
        assert self.min_close is not None and self.min_lower is not None
        if close > self.max_close:
            self.max_close = close
        if value > self.max_upper:
            self.max_upper = value
        if close < self.min_lower:
            self.min_lower = value
        if value < self.min_lower:
            self.min_lower = value

        self.max_upper_history.append(self.max_upper)
        self.min_lower_history.append(self.min_lower)
        if len(self.max_upper_history) < 4:
            return False, False
        highs = list(self.max_upper_history)
        lows = list(self.min_lower_history)
        pivot_high = highs[-1] == highs[-3] and highs[-3] != highs[-4]
        pivot_low = lows[-1] == lows[-3] and lows[-3] != lows[-4]
        return pivot_high, pivot_low


class ObvMacdIndicatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based OBV MACD pivot strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    obv_length: PositiveInt = 1
    ma_length: PositiveInt = 9
    slow_length: PositiveInt = 26
    regression_length: PositiveInt = 2
    pivot_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.012785
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.015342


class ObvMacdIndicator(Strategy):
    """Bar-based migration of FMZ strategy 366938.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy fixed 0.001 BTC
    maps to ``order_fraction`` at the benchmark-window median close. A reversal closes
    the open position reduce-only first and opens only in ``on_position_closed`` once
    flat with no pending orders. The source has no loss exit, so ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) is checked on every completed signal bar;
    it cancels open orders and closes reduce-only, latching until flat with nothing
    pending. A net position without a strategy position record is closed through the
    same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open stop and exit latch.
    """

    def __init__(self, config: ObvMacdIndicatorConfig) -> None:
        super().__init__(config)
        if config.regression_length < 2:
            raise ValueError("Regression length must be at least two")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.indicator = _ObvMacd(
            config.obv_length,
            config.ma_length,
            config.slow_length,
            config.regression_length,
            config.pivot_period,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        pivot_high, pivot_low = self.indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        if trade:
            self._trade(bar, pivot_high, pivot_low)

    def _trade(self, bar: Bar, pivot_high: bool, pivot_low: bool) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        position = "LONG" if is_long else "SHORT" if is_short else "FLAT"
        action = pivot_action(pivot_high, pivot_low, position)
        if action == "ENTER_LONG":
            side = OrderSide.BUY
        elif action == "ENTER_SHORT":
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
