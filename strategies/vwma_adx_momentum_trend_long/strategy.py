from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import floor

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.core.data import Data
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwma-adx-momentum-trend-long"


class WilderRma:
    """Calculate Pine Script RMA with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one available observation and return the current RMA."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class VwmaWindow:
    """Maintain a volume-weighted moving average over available values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[tuple[float, float]] = deque(maxlen=period)

    def update(self, value: float | None, volume: float) -> float | None:
        """Return the VWMA after a complete window of non-null observations."""
        if value is None:
            return None
        self.values.append((value, volume))
        if len(self.values) < self.period:
            return None
        denominator = sum(weight for _, weight in self.values)
        if denominator == 0.0:
            return None
        return sum(item * weight for item, weight in self.values) / denominator


class LinearPercentileWindow:
    """Match Pine linear-interpolation percentiles over a rolling window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float, percentage: float) -> float | None:
        """Add one value and return the requested percentile when initialized."""
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        ordered = sorted(self.values)
        rank = percentage / 100.0 * (self.period - 1)
        lower = floor(rank)
        upper = min(lower + 1, self.period - 1)
        fraction = rank - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


class PineCustomDmi:
    """Reproduce the source DMI offsets and volume-weighted ADX formula."""

    def __init__(self, dmi_period: int, adx_period: int) -> None:
        self.true_range = WilderRma(dmi_period)
        self.plus_movement = WilderRma(dmi_period)
        self.minus_movement = WilderRma(dmi_period)
        self.adx = VwmaWindow(adx_period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[float, float, float] | None:
        """Return ``(adx, offset_plus_di, offset_minus_di)`` when ready."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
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

        denominator = smoothed_range if smoothed_range != 0.0 else 1.0
        plus = 100.0 * smoothed_plus / denominator + 11.0
        minus = 100.0 * smoothed_minus / denominator - 11.0
        directional_sum = plus + minus
        ratio_denominator = directional_sum if directional_sum != 0.0 else 1.0
        adx_source = abs(plus - minus - 11.0) / ratio_denominator
        adx = self.adx.update(adx_source, volume)
        if adx is None:
            return None
        return 100.0 * adx, plus, minus


@dataclass(frozen=True)
class SignalSnapshot:
    """Describe the completed-bar signal and source adaptive average."""

    enter_long: bool
    adaptive_average: float | None
    stop_source: float | None


class SignalEngine:
    """Evaluate the source strategy on completed one-hour bars."""

    def __init__(
        self,
        fast_vwma_period: int,
        slow_vwma_period: int,
        channel_period: int,
        channel_high_weight: float,
        channel_factor: float,
        dmi_period: int,
        adx_period: int,
        adx_threshold: float,
        dmi_spread_threshold: float,
        volume_percentile_period: int,
        volume_lower_percentile: float,
        volume_upper_percentile: float,
        channel_slope_min_pct: float,
        roc_period: int,
        roc_min_pct: float,
    ) -> None:
        self.fast = VwmaWindow(fast_vwma_period)
        self.slow = VwmaWindow(slow_vwma_period)
        self.highest_vwma = VwmaWindow(channel_period)
        self.lowest_vwma = VwmaWindow(channel_period)
        self.channel_prices: deque[float] = deque(maxlen=channel_period)
        self.recent_highs: deque[float] = deque(maxlen=2)
        self.roc_closes: deque[float] = deque(maxlen=roc_period + 1)
        self.volume_values: deque[float] = deque(maxlen=volume_percentile_period)
        self.dmi = PineCustomDmi(dmi_period, adx_period)
        self.channel_period = channel_period
        self.channel_high_weight = channel_high_weight
        self.channel_factor = channel_factor
        self.adx_threshold = adx_threshold
        self.dmi_spread_threshold = dmi_spread_threshold
        self.volume_percentile_period = volume_percentile_period
        self.volume_lower_percentile = volume_lower_percentile
        self.volume_upper_percentile = volume_upper_percentile
        self.channel_slope_min_pct = channel_slope_min_pct
        self.roc_period = roc_period
        self.roc_min_pct = roc_min_pct
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.previous_channel: float | None = None

    @staticmethod
    def _percentile(values: deque[float], percentage: float) -> float:
        """Return a linear-interpolation percentile for a complete window."""
        ordered = sorted(values)
        rank = percentage / 100.0 * (len(ordered) - 1)
        lower = floor(rank)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = rank - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

    def update(self, open_: float, high: float, low: float, close: float, volume: float) -> SignalSnapshot:
        """Consume one completed bar and return its deterministic signal state."""
        fast = self.fast.update(close, volume)
        slow = self.slow.update(close, volume)
        self.channel_prices.append(close)
        highest = max(self.channel_prices) if len(self.channel_prices) == self.channel_period else None
        lowest = min(self.channel_prices) if len(self.channel_prices) == self.channel_period else None
        high_average = self.highest_vwma.update(highest, volume)
        low_average = self.lowest_vwma.update(lowest, volume)
        channel = None
        if high_average is not None and low_average is not None:
            channel = (
                self.channel_high_weight * high_average
                + (1.0 - self.channel_high_weight) * low_average
            ) * self.channel_factor

        hlcc4 = (high + low + close + close) / 4.0
        volume_value = volume * hlcc4
        self.volume_values.append(volume_value)
        volume_ok = False
        if len(self.volume_values) == self.volume_percentile_period:
            lower_percentile = self._percentile(self.volume_values, self.volume_lower_percentile)
            upper_percentile = self._percentile(self.volume_values, self.volume_upper_percentile)
            volume_ok = volume_value > lower_percentile and volume_value < upper_percentile

        dmi_values = self.dmi.update(high, low, close, volume)
        self.roc_closes.append(close)
        roc_ok = False
        if len(self.roc_closes) == self.roc_period + 1:
            base_close = self.roc_closes[0]
            roc_ok = base_close != 0.0 and (close - base_close) * 100.0 / base_close > self.roc_min_pct

        crossed_up = (
            fast is not None
            and slow is not None
            and self.previous_fast is not None
            and self.previous_slow is not None
            and fast > slow
            and self.previous_fast <= self.previous_slow
        )
        trend_ok = False
        if channel is not None and self.previous_channel is not None and self.previous_channel != 0.0:
            selected_price = close if close > open_ else open_
            slope = (channel - self.previous_channel) * 100.0 / self.previous_channel
            trend_ok = selected_price > channel and slope >= self.channel_slope_min_pct

        dmi_ok = False
        if dmi_values is not None:
            adx, plus, minus = dmi_values
            dmi_ok = adx > self.adx_threshold and plus - abs(minus) > self.dmi_spread_threshold

        self.previous_fast = fast
        self.previous_slow = slow
        self.previous_channel = channel
        self.recent_highs.append(high)
        stop_source = self.recent_highs[0] if len(self.recent_highs) == 2 else None
        return SignalSnapshot(
            enter_long=bool(crossed_up and trend_ok and roc_ok and volume_ok and dmi_ok),
            adaptive_average=channel,
            stop_source=stop_source,
        )


class VwmaAdxMomentumTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 446985 one-hour long strategy.

    The legacy fixed ``trade_size`` (1 ETH) is replaced by managed capital-fraction
    sizing: ``initial_capital * leverage * order_fraction`` is the target opening
    notional, capped by Runtime current equity.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    fast_vwma_period: PositiveInt = 9
    slow_vwma_period: PositiveInt = 14
    channel_period: PositiveInt = 89
    channel_high_weight: PositiveFloat = 0.1
    channel_factor: PositiveFloat = 0.995
    dmi_period: PositiveInt = 7
    adx_period: PositiveInt = 10
    adx_threshold: PositiveFloat = 18.0
    dmi_spread_threshold: PositiveFloat = 15.0
    volume_percentile_period: PositiveInt = 60
    volume_lower_percentile: PositiveFloat = 15.0
    volume_upper_percentile: PositiveFloat = 95.0
    channel_slope_min_pct: float = -0.2
    roc_period: PositiveInt = 10
    roc_min_pct: float = -2.0
    stop_multiplier: PositiveFloat = 0.98
    max_holding_bars: PositiveInt = 66
    warmup_days: PositiveInt = 8
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class VwmaAdxMomentumTrendLong(Strategy):
    """Faithful bar-based migration of FMZ strategy 446985.

    Managed runtime contract: the long entry goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The source reduce-only stop
    (pre-entry bar high x ``stop_multiplier``) rests at the venue after the fill. Time
    and channel exits cancel open orders and close reduce-only, latched until actually
    flat with no pending orders. An open long without a resting reduce-only stop (for
    example after a restart, when the pre-entry stop anchor is unknown) is closed through
    the same latch rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    restart protection for a position without its source stop.
    """

    def __init__(self, config: VwmaAdxMomentumTrendLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_multiplier < 1.0:
            raise ValueError("stop_multiplier must be at least 0.01 and below 1")
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        if config.fast_vwma_period >= config.slow_vwma_period:
            raise ValueError("fast_vwma_period must be less than slow_vwma_period")
        if config.volume_lower_percentile >= config.volume_upper_percentile:
            raise ValueError("volume_lower_percentile must be less than volume_upper_percentile")
        self.instrument: Instrument | None = None
        self.signals = self._create_signal_engine()
        self.holding_bars = 0
        self.entry_order_id: ClientOrderId | None = None
        self.pending_stop_price: float | None = None
        self._exit_pending = False

    def _create_signal_engine(self) -> SignalEngine:
        """Build a fresh signal engine from the immutable strategy config."""
        return SignalEngine(
            fast_vwma_period=self.config.fast_vwma_period,
            slow_vwma_period=self.config.slow_vwma_period,
            channel_period=self.config.channel_period,
            channel_high_weight=self.config.channel_high_weight,
            channel_factor=self.config.channel_factor,
            dmi_period=self.config.dmi_period,
            adx_period=self.config.adx_period,
            adx_threshold=self.config.adx_threshold,
            dmi_spread_threshold=self.config.dmi_spread_threshold,
            volume_percentile_period=self.config.volume_percentile_period,
            volume_lower_percentile=self.config.volume_lower_percentile,
            volume_upper_percentile=self.config.volume_upper_percentile,
            channel_slope_min_pct=self.config.channel_slope_min_pct,
            roc_period=self.config.roc_period,
            roc_min_pct=self.config.roc_min_pct,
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

    def on_historical_data(self, data: Data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        snapshot = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # Risk exit runs before signal checks: latched exits and unprotected longs.
        if self._exit_pending or (is_long and not self._has_reduce_only_orders()):
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long:
            self.holding_bars += 1
            timed_out = self.holding_bars > self.config.max_holding_bars
            below_channel = snapshot.adaptive_average is not None and bar.close.as_double() < snapshot.adaptive_average
            if timed_out or below_channel:
                self._latch_exit(True)
            return

        self.holding_bars = 0
        if not snapshot.enter_long or snapshot.stop_source is None or self._has_pending_orders():
            return
        self.pending_stop_price = snapshot.stop_source * self.config.stop_multiplier
        self._submit_entry(bar.close.as_double())

    def _update_signal(self, bar: Bar) -> SignalSnapshot:
        """Update the pure signal engine from one completed source bar."""
        return self.signals.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy owns any active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_reduce_only_orders(self) -> bool:
        """Return whether a reduce-only stop or close is resting or in flight."""
        orders = [
            *self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
            *self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id),
        ]
        return any(order.is_reduce_only for order in orders)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.pending_stop_price = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _submit_entry(self, price: float) -> None:
        """Submit the source long market entry with managed sizing."""
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            self.pending_stop_price = None
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
        )
        self.entry_order_id = order.client_order_id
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

    def on_event(self, event) -> None:
        """Attach the fixed source stop after the entry position opens."""
        if isinstance(event, PositionOpened) and event.opening_order_id == self.entry_order_id:
            self._submit_stop(event.quantity)
        elif isinstance(event, PositionClosed) and event.instrument_id == self.config.instrument_id:
            self.holding_bars = 0
            self.entry_order_id = None
            self.pending_stop_price = None

    def _submit_stop(self, quantity) -> None:
        """Submit the reduce-only stop derived from the pre-entry bar high."""
        if self.instrument is None or self.pending_stop_price is None:
            return
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=self.instrument.make_price(self.pending_stop_price),
            trigger_type=TriggerType.LAST_PRICE,
            reduce_only=True,
        )
        self.submit_order(stop_order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._create_signal_engine()
        self.holding_bars = 0
        self.entry_order_id = None
        self.pending_stop_price = None
        self._exit_pending = False
