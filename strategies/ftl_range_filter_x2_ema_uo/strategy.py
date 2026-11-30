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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    """Calculate the recursive EMA used by Pine Script."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one value and return the current EMA, or the prior value for NA input."""
        if value is None:
            return self.value
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class RangeFilter:
    """Reproduce the two-stage smooth range and stateful Pine range filter."""

    def __init__(self, period: int, multiplier: float) -> None:
        self.first_ema = PineEma(period)
        self.second_ema = PineEma(period * 2 - 1)
        self.multiplier = multiplier
        self.previous_source: float | None = None
        self.filtered: float | None = None
        self.upward = 0
        self.downward = 0

    def update(self, source: float) -> tuple[float, int, int] | None:
        """Return ``(filtered_value, upward_count, downward_count)`` when ready."""
        change = None if self.previous_source is None else abs(source - self.previous_source)
        self.previous_source = source
        average_range = self.first_ema.update(change)
        smooth_range = self.second_ema.update(average_range)
        if change is None or smooth_range is None:
            return None
        smooth_range *= self.multiplier
        previous_filter = self.filtered if self.filtered is not None else 0.0
        if source > previous_filter:
            filtered = previous_filter if source - smooth_range < previous_filter else source - smooth_range
        else:
            filtered = previous_filter if source + smooth_range > previous_filter else source + smooth_range
        if filtered > previous_filter:
            self.upward += 1
            self.downward = 0
        elif filtered < previous_filter:
            self.upward = 0
            self.downward += 1
        self.filtered = filtered
        return filtered, self.upward, self.downward


class UltimateOscillator:
    """Calculate Pine's 4:2:1 Ultimate Oscillator from completed bars."""

    def __init__(self, fast: int, middle: int, slow: int) -> None:
        self.fast = fast
        self.middle = middle
        self.slow = slow
        self.buying_pressure: deque[float] = deque(maxlen=slow)
        self.true_range: deque[float] = deque(maxlen=slow)
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the oscillator after the complete slow window is available."""
        if self.previous_close is None:
            self.previous_close = close
            return None
        adjusted_high = max(high, self.previous_close)
        adjusted_low = min(low, self.previous_close)
        self.buying_pressure.append(close - adjusted_low)
        self.true_range.append(adjusted_high - adjusted_low)
        self.previous_close = close
        if len(self.buying_pressure) < self.slow:
            return None

        def average(length: int) -> float | None:
            range_sum = sum(tuple(self.true_range)[-length:])
            if range_sum == 0.0:
                return None
            return sum(tuple(self.buying_pressure)[-length:]) / range_sum

        fast_average = average(self.fast)
        middle_average = average(self.middle)
        slow_average = average(self.slow)
        if fast_average is None or middle_average is None or slow_average is None:
            return None
        return 100.0 * (4.0 * fast_average + 2.0 * middle_average + slow_average) / 7.0


@dataclass(frozen=True)
class SignalDecision:
    """Represent an entry direction emitted by one completed source bar."""

    direction: str | None


class SignalEngine:
    """Evaluate the source range-filter flip with EMA and UO entry filters."""

    def __init__(
        self,
        leading_period: int,
        leading_multiplier: float,
        trigger_period: int,
        trigger_multiplier: float,
        ema_length: int,
        uo_fast_length: int,
        uo_middle_length: int,
        uo_slow_length: int,
        overbought_level: float,
        oversold_level: float,
        long_when_not_overbought: bool,
        long_only_above_ema: bool,
        short_when_not_oversold: bool,
        short_only_below_ema: bool,
    ) -> None:
        self.leading_filter = RangeFilter(leading_period, leading_multiplier)
        self.trigger_filter = RangeFilter(trigger_period, trigger_multiplier)
        self.ema = PineEma(ema_length)
        self.uo = UltimateOscillator(uo_fast_length, uo_middle_length, uo_slow_length)
        self.overbought_level = overbought_level
        self.oversold_level = oversold_level
        self.long_when_not_overbought = long_when_not_overbought
        self.long_only_above_ema = long_only_above_ema
        self.short_when_not_oversold = short_when_not_oversold
        self.short_only_below_ema = short_only_below_ema
        self.condition_state = 0
        self.previous_leading_source: float | None = None

    def update(self, open_price: float, high: float, low: float, close: float) -> SignalDecision:
        """Return the filtered reversal signal for one completed two-hour bar."""
        leading_source = (high + low) / 2.0
        trigger_source = (open_price + high + low + close) / 4.0
        source_changed = self.previous_leading_source is not None and leading_source != self.previous_leading_source
        self.previous_leading_source = leading_source
        self.leading_filter.update(leading_source)
        trigger = self.trigger_filter.update(trigger_source)
        ema = self.ema.update(close)
        uo = self.uo.update(high, low, close)
        if trigger is None:
            return SignalDecision(None)

        filtered, upward, downward = trigger
        long_raw = leading_source > filtered and upward > 0 and source_changed
        short_raw = leading_source < filtered and downward > 0 and source_changed
        previous_state = self.condition_state
        if long_raw:
            self.condition_state = 1
        elif short_raw:
            self.condition_state = -1

        long_signal = long_raw and previous_state == -1
        short_signal = short_raw and previous_state == 1
        if long_signal and self.long_when_not_overbought:
            long_signal = uo is not None and uo <= self.overbought_level
        if long_signal and self.long_only_above_ema:
            long_signal = ema is not None and close > ema
        if short_signal and self.short_when_not_oversold:
            short_signal = uo is not None and uo >= self.oversold_level
        if short_signal and self.short_only_below_ema:
            short_signal = ema is not None and close < ema
        return SignalDecision("LONG" if long_signal else "SHORT" if short_signal else None)


STRATEGY_SLUG = "ftl-range-filter-x2-ema-uo"


class FtlRangeFilterX2EmaUoConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 362887 two-hour strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    leading_period: PositiveInt = 30
    leading_multiplier: PositiveFloat = 2.6
    trigger_period: PositiveInt = 48
    trigger_multiplier: PositiveFloat = 3.4
    ema_length: PositiveInt = 144
    uo_fast_length: PositiveInt = 7
    uo_middle_length: PositiveInt = 14
    uo_slow_length: PositiveInt = 28
    overbought_level: PositiveFloat = 60.0
    oversold_level: PositiveFloat = 40.0
    long_when_not_overbought: bool = True
    long_only_above_ema: bool = True
    short_when_not_oversold: bool = True
    short_only_below_ema: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77
    warmup_days: PositiveInt = 14


class FtlRangeFilterX2EmaUo(Strategy):
    """Bar-based migration of the FMZ dual range-filter signal strategy.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The legacy
    fixed ``trade_size`` of 1.0 BTC maps to ``order_fraction`` at the benchmark
    median price. A reversal closes reduce-only first and opens the new side
    only once flat with no working orders. The source has no price stop, so a
    ``stop_loss_pct`` stop from the actual average fill is checked on completed
    bars; it cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FtlRangeFilterX2EmaUoConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        if int(config.bar_type.spec.timedelta.total_seconds()) != 2 * 60 * 60:
            raise ValueError("bar_type must use the source two-hour timeframe")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()

    def _new_signal_engine(self) -> SignalEngine:
        """Build a fresh signal engine from the immutable strategy configuration."""
        return SignalEngine(
            leading_period=self.config.leading_period,
            leading_multiplier=self.config.leading_multiplier,
            trigger_period=self.config.trigger_period,
            trigger_multiplier=self.config.trigger_multiplier,
            ema_length=self.config.ema_length,
            uo_fast_length=self.config.uo_fast_length,
            uo_middle_length=self.config.uo_middle_length,
            uo_slow_length=self.config.uo_slow_length,
            overbought_level=self.config.overbought_level,
            oversold_level=self.config.oversold_level,
            long_when_not_overbought=self.config.long_when_not_overbought,
            long_only_above_ema=self.config.long_only_above_ema,
            short_when_not_oversold=self.config.short_when_not_oversold,
            short_only_below_ema=self.config.short_only_below_ema,
        )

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
        decision = self._update_signal(bar)
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        loss_stop = (is_long or is_short) and self._loss_stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or loss_stop:
            self._run_exit_latch(is_long, is_short)
            return
        if decision.direction is None or self._has_pending():
            return
        if (decision.direction == "LONG" and is_long) or (decision.direction == "SHORT" and is_short):
            return
        side = OrderSide.BUY if decision.direction == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if is_long or is_short:
            self._reverse(side, close)
            return
        self._enter(side, close)

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update all calculations from one completed source bar."""
        return self.signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)


    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self._pending_reversal = None
        self._exit_pending = False
