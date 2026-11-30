from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "momentum-equilibrium-channel-trend-tracking"


class ExponentialMovingAverage:
    """Calculate Pine Script's recursive EMA from completed observations."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Add one value and return the current recursive average."""
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class SimpleMovingAverage:
    """Maintain a fixed-width arithmetic mean of completed observations."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        """Return the mean only after the source window is full."""
        self.values.append(value)
        if len(self.values) < self.values.maxlen:
            return None
        return sum(self.values) / len(self.values)


class WilderRma:
    """Calculate Pine Script's RMA with an SMA seed and skipped missing values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Return the RMA once enough non-missing observations have arrived."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


@dataclass(frozen=True)
class ChannelSignal:
    """Signal result for one bar: entry, middle-line exit, and channel levels."""

    enter_long: bool
    exit_long: bool
    middle: float
    upper: float
    lower: float
    plus_di: float | None
    minus_di: float | None


class MomentumEquilibriumSignalEngine:
    """Calculate the source ribbon, Keltner channel, and DMI conditions."""

    def __init__(
        self,
        ribbon_period: int,
        keltner_period: int,
        keltner_multiplier: float,
        di_length: int,
        di_trigger_level: float,
        trend_filter_enabled: bool,
        use_true_range: bool,
    ) -> None:
        self.close_ema = ExponentialMovingAverage(ribbon_period)
        self.close_sma = SimpleMovingAverage(ribbon_period)
        self.channel_middle = ExponentialMovingAverage(keltner_period)
        self.channel_range = ExponentialMovingAverage(keltner_period)
        self.true_range_rma = WilderRma(di_length)
        self.plus_movement_rma = WilderRma(di_length)
        self.minus_movement_rma = WilderRma(di_length)
        self.keltner_multiplier = keltner_multiplier
        self.di_trigger_level = di_trigger_level
        self.trend_filter_enabled = trend_filter_enabled
        self.use_true_range = use_true_range
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.previous_volume: float | None = None

    def update(self, open_: float, high: float, low: float, close: float, volume: float) -> ChannelSignal:
        """Consume one completed bar and return the source decision and levels."""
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

        ribbon_ema = self.close_ema.update(close)
        ribbon_sma = self.close_sma.update(close)
        middle = self.channel_middle.update(close)
        source_range = true_range if self.use_true_range else high - low
        average_range = self.channel_range.update(source_range)
        upper = middle + average_range * self.keltner_multiplier
        lower = middle - average_range * self.keltner_multiplier

        smoothed_range = self.true_range_rma.update(true_range)
        smoothed_plus = self.plus_movement_rma.update(plus_dm)
        smoothed_minus = self.minus_movement_rma.update(minus_dm)
        plus_di: float | None = None
        minus_di: float | None = None
        if smoothed_range is not None and smoothed_plus is not None and smoothed_minus is not None:
            if smoothed_range == 0.0:
                plus_di = 0.0
                minus_di = 0.0
            else:
                plus_di = 100.0 * smoothed_plus / smoothed_range
                minus_di = 100.0 * smoothed_minus / smoothed_range

        dmi_ready = plus_di is not None and minus_di is not None
        ribbon_up = ribbon_sma is not None and ribbon_sma < ribbon_ema
        volume_rising = self.previous_volume is not None and volume > self.previous_volume
        channel_breakout = open_ > lower and open_ < upper and close > upper
        long_condition = (
            dmi_ready
            and channel_breakout
            and plus_di > minus_di  # type: ignore[operator]
            and plus_di > self.di_trigger_level  # type: ignore[operator]
            and volume_rising
        )
        enter_long = long_condition and (ribbon_up if self.trend_filter_enabled else True)

        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        self.previous_volume = volume
        return ChannelSignal(
            enter_long=enter_long,
            exit_long=close < middle,
            middle=middle,
            upper=upper,
            lower=lower,
            plus_di=plus_di,
            minus_di=minus_di,
        )


class MomentumEquilibriumChannelTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based migration of FMZ strategy 435167."""

    instrument_id: InstrumentId
    bar_type: BarType
    trend_filter_enabled: bool = True
    ribbon_period: PositiveInt = 30
    use_true_range: bool = True
    keltner_period: PositiveInt = 80
    keltner_multiplier: PositiveFloat = 3.0
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    di_trigger_level: PositiveFloat = 32.0
    take_profit_1_pct: PositiveFloat = 8.0
    take_profit_1_qty_pct: PositiveFloat = 20.0
    take_profit_2_pct: PositiveFloat = 16.0
    take_profit_2_qty_pct: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class MomentumEquilibriumChannelTrendTracking(Strategy):
    """Long-only Keltner breakout strategy migrated from FMZ 435167.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy fixed 1-unit order maps to ``order_fraction``). The source has no loss
    exit, so a ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is
    checked on every completed bar; it cancels open orders and closes reduce-only,
    latching until actually flat with nothing pending. A net position without a
    strategy position record, or an unexpected short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.

    The source reduce-only partial take-profit limits are kept; they rest while long
    and are cancelled by the middle-line exit and by the loss-exit latch.
    """

    def __init__(self, config: MomentumEquilibriumChannelTrendTrackingConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        if config.take_profit_1_qty_pct + config.take_profit_2_qty_pct > 100.0:
            raise ValueError("take-profit quantities must not exceed 100 percent")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signals = self._new_signal_engine()
        self.entry_order_id = None

    def _new_signal_engine(self) -> MomentumEquilibriumSignalEngine:
        """Return a fresh signal engine configured with the source parameters."""
        return MomentumEquilibriumSignalEngine(
            ribbon_period=self.config.ribbon_period,
            keltner_period=self.config.keltner_period,
            keltner_multiplier=self.config.keltner_multiplier,
            di_length=self.config.di_length,
            di_trigger_level=self.config.di_trigger_level,
            trend_filter_enabled=self.config.trend_filter_enabled,
            use_true_range=self.config.use_true_range,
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
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(bar.low.as_double()))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        enter_long, exit_long = signals
        if is_long:
            if exit_long:
                self.cancel_all_orders(trade_id)
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if enter_long and not self._has_pending():
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Update the source engine and return ``(enter_long, exit_long)``."""
        signal = self._update_signal(bar)
        return signal.enter_long, signal.exit_long

    def _update_signal(self, bar: Bar) -> ChannelSignal:
        """Convert one Nautilus bar into the pure source signal input structure."""
        return self.signals.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending(self) -> bool:
        """Return whether this strategy owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit the managed long market entry and remember its client order ID."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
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

    def on_order_filled(self, event) -> None:
        if event.client_order_id != self.entry_order_id or self.instrument is None:
            return
        self._submit_take_profit(event.last_px.as_double(), event.last_qty.as_double())

    def _submit_take_profit(self, entry_price: float, entry_quantity: float) -> None:
        """Submit the two source partial-profit limit orders after the entry fills."""
        assert self.instrument is not None
        levels = (
            (self.config.take_profit_1_pct, self.config.take_profit_1_qty_pct),
            (self.config.take_profit_2_pct, self.config.take_profit_2_qty_pct),
        )
        for target_pct, quantity_pct in levels:
            try:
                quantity = self.instrument.make_qty(entry_quantity * quantity_pct / 100.0, round_down=True)
                price = self.instrument.make_price(entry_price * (1.0 + target_pct / 100.0))
            except ValueError:
                self.log.warning(f"Take-profit quantity below instrument minimum: {quantity_pct}")
                continue
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                price=price,
                reduce_only=True,
            )
            self.submit_order(order)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self.entry_order_id = None
        self._exit_pending = False
