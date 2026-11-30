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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    """Calculate TradingView-style RSI using Wilder's moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return None
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period

        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = None


@dataclass(frozen=True)
class _Signals:
    """Return structure for one completed bar's entry and exit decisions."""

    enter_long: bool
    exit_long: bool
    ema_cross_entry: bool
    reentry: bool
    recent_high_reentry: bool


STRATEGY_SLUG = "dual-ema-relative-strength-adaptive"


def _stop_hit(avg_entry_price: float | None, low: float, stop_loss_pct: float) -> bool:
    """Long stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not missed by float rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)


class DualEmaRelativeStrengthAdaptiveConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 13
    slow_ema_period: PositiveInt = 21
    rsi_period: PositiveInt = 14
    rsi_entry_threshold: PositiveFloat = 60.0
    rsi_exit_threshold: PositiveFloat = 50.0
    relative_strength_period: PositiveInt = 55
    recent_high_period: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 260
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualEmaRelativeStrengthAdaptive(Strategy):
    """Long-only daily port of FMZ strategy 473940.

    The FMZ source compares the current swap close with the same swap's daily
    close. On daily source bars that ratio is one, so its EMA remains positive.
    The 52-week value is calculated by the source but never attached to an exit
    order, and the recent-high crossover includes the current high and therefore
    cannot trigger for valid OHLC bars. Both source behaviors are preserved.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A
    ``stop_loss_pct`` stop from the actual average fill, checked on completed
    bars, latches a reduce-only exit until flat with no working orders.
    """

    def __init__(self, config: DualEmaRelativeStrengthAdaptiveConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.rsi_exit_threshold >= config.rsi_entry_threshold:
            raise ValueError("rsi_exit_threshold must be less than rsi_entry_threshold")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._relative_strength_ema = ExponentialMovingAverage(
            int(config.relative_strength_period),
        )
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._recent_highs: deque[float] = deque(
            maxlen=int(config.recent_high_period),
        )
        self._previous_close: float | None = None
        self._previous_fast_ema: float | None = None
        self._previous_slow_ema: float | None = None
        self._previous_recent_high: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        instrument_id = self.config.instrument_id
        if self._exit_pending or (
            self.portfolio.is_net_long(instrument_id) and self._stop_required(bar)
        ):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if signals is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            if signals.exit_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signals.enter_long:
            self._enter(bar.close.as_double())

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar) -> _Signals | None:
        return self._advance_values(
            high=bar.high.as_double(),
            close=bar.close.as_double(),
        )

    def _advance_values(self, high: float, close: float) -> _Signals | None:
        previous_close = self._previous_close
        previous_fast = self._previous_fast_ema
        previous_slow = self._previous_slow_ema
        previous_recent_high = self._previous_recent_high

        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        # The source requests the same swap at the same daily resolution.
        self._relative_strength_ema.update_raw(1.0)
        current_rsi = self._rsi.update(close)
        self._recent_highs.append(high)
        current_recent_high = max(self._recent_highs)

        current_fast = float(self._fast_ema.value)
        current_slow = float(self._slow_ema.value)
        self._previous_close = close
        self._previous_fast_ema = current_fast
        self._previous_slow_ema = current_slow
        self._previous_recent_high = current_recent_high

        if not (
            self._fast_ema.initialized
            and self._slow_ema.initialized
            and self._relative_strength_ema.initialized
        ):
            return None
        if current_rsi is None or previous_close is None:
            return None
        if previous_fast is None or previous_slow is None:
            return None

        relative_strength = float(self._relative_strength_ema.value)
        ema_cross_entry = (
            current_fast > current_slow
            and previous_fast <= previous_slow
        )
        trend_entry = (
            close > current_fast
            and current_rsi > float(self.config.rsi_entry_threshold)
            and relative_strength > 0.0
        )
        reentry = (
            close > current_fast
            and previous_close <= previous_fast
            and current_fast > current_slow
            and relative_strength > 0.0
        )
        recent_high_reentry = (
            previous_recent_high is not None
            and close > current_recent_high
            and previous_close <= previous_recent_high
        )
        exit_long = (
            close < current_slow
            or current_rsi < float(self.config.rsi_exit_threshold)
            or relative_strength < 0.0
        )
        return _Signals(
            enter_long=(
                ema_cross_entry
                or trend_entry
                or reentry
                or recent_high_reentry
            ),
            exit_long=exit_long,
            ema_cross_entry=ema_cross_entry,
            reentry=reentry,
            recent_high_reentry=recent_high_reentry,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._relative_strength_ema.reset()
        self._rsi.reset()
        self._recent_highs.clear()
        self._previous_close = None
        self._previous_fast_ema = None
        self._previous_slow_ema = None
        self._previous_recent_high = None
        self._exit_pending = False
