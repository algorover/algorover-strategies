from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
import math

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


STRATEGY_SLUG = "villa-dinamic-pivot-supertrend-strategy"


class WilderAverage:
    """Track Pine RMA values with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class ExponentialAverage:
    """Track Pine EMA values from the first available source value."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


@dataclass(frozen=True)
class SignalDecision:
    """Describe one completed-bar entry and its frozen protective prices."""

    side: str
    stop_price: float
    target_price: float


@dataclass
class ActiveTrade:
    """Hold the source lifecycle state captured when an entry is submitted."""

    side: str
    entry_price: float
    stop_price: float
    target_price: float


def protective_exit_hit(
    *,
    side: str,
    high: float,
    low: float,
    stop_price: float,
    target_price: float,
) -> bool:
    """Return whether a completed bar reached a protective price.

    A stop wins when both prices occur in one bar because OHLC data cannot
    reconstruct the intrabar path.
    """
    if side == "LONG":
        return low <= stop_price or high >= target_price
    return high >= stop_price or low <= target_price


class VillaDinamicPivotSupertrendSignal:
    """Reproduce the source indicators and completed-bar entry conditions."""

    def __init__(
        self,
        *,
        use_ema_filter: bool,
        use_dema_angle_filter: bool,
        use_dema_filter: bool,
        take_every_supertrend_signal: bool,
        stop_at_supertrend: bool,
        stop_loss_atr_multiplier: float,
        take_profit_atr_multiplier: float,
        dema_angle_threshold: float,
        dema_angle_lookback: int,
        pivot_period: int,
        pivot_atr_factor: float,
        pivot_atr_period: int,
        dema_length: int,
        ema1_length: int,
        ema2_length: int,
        ema3_length: int,
        supertrend_atr_period: int,
        supertrend_multiplier: float,
    ) -> None:
        self.use_ema_filter = use_ema_filter
        self.use_dema_angle_filter = use_dema_angle_filter
        self.use_dema_filter = use_dema_filter
        self.take_every_supertrend_signal = take_every_supertrend_signal
        self.stop_at_supertrend = stop_at_supertrend
        self.stop_loss_atr_multiplier = stop_loss_atr_multiplier
        self.take_profit_atr_multiplier = take_profit_atr_multiplier
        self.dema_angle_threshold = dema_angle_threshold
        self.dema_angle_lookback = dema_angle_lookback
        self.pivot_period = pivot_period
        self.pivot_atr_factor = pivot_atr_factor
        self.pivot_window: deque[tuple[float, float]] = deque(maxlen=2 * pivot_period + 1)
        self.pivot_atr = WilderAverage(pivot_atr_period)
        self.normal_atr = WilderAverage(supertrend_atr_period)
        self.exit_atr = WilderAverage(14)
        self.dema_ema1 = ExponentialAverage(dema_length)
        self.dema_ema2 = ExponentialAverage(dema_length)
        self.ema1 = ExponentialAverage(ema1_length)
        self.ema2 = ExponentialAverage(ema2_length)
        self.ema3 = ExponentialAverage(ema3_length)
        self.supertrend_multiplier = supertrend_multiplier
        self.previous_close: float | None = None
        self.center: float | None = None
        self.pivot_up: float | None = None
        self.pivot_down: float | None = None
        self.pivot_trend = 1
        self.normal_up: float | None = None
        self.normal_down: float | None = None
        self.previous_normal_up: float | None = None
        self.previous_normal_down: float | None = None
        self.normal_trend = 1
        self.dema_history: deque[float] = deque(maxlen=dema_angle_lookback + 1)

    def update(self, *, high: float, low: float, close: float) -> SignalDecision | None:
        """Update all source indicators and return a new flat-position entry."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )

        self.pivot_window.append((high, low))
        pivot_high, pivot_low = self._confirmed_pivots()
        last_pivot = pivot_high if pivot_high is not None else pivot_low
        if last_pivot is not None:
            self.center = last_pivot if self.center is None else (self.center * 2.0 + last_pivot) / 3.0

        pivot_atr = self.pivot_atr.update(true_range)
        previous_pivot_trend = self.pivot_trend
        self._update_pivot_supertrend(close=close, atr=pivot_atr)
        pivot_buy = self.pivot_trend == 1 and previous_pivot_trend == -1
        pivot_sell = self.pivot_trend == -1 and previous_pivot_trend == 1

        normal_atr = self.normal_atr.update(true_range)
        previous_normal_trend = self.normal_trend
        self._update_normal_supertrend(high=high, low=low, close=close, atr=normal_atr)
        normal_buy = self.normal_trend == 1 and previous_normal_trend == -1
        normal_sell = self.normal_trend == -1 and previous_normal_trend == 1
        exit_atr = self.exit_atr.update(true_range)

        ema_fd = self.dema_ema1.update(close)
        dema = 2.0 * ema_fd - self.dema_ema2.update(ema_fd)
        ema1 = self.ema1.update(close)
        ema2 = self.ema2.update(close)
        ema3 = self.ema3.update(close)
        self.dema_history.append(dema)
        previous_close = self.previous_close
        self.previous_close = close

        if len(self.dema_history) <= self.dema_angle_lookback:
            return None
        old_dema = self.dema_history[0]
        dema_angle = math.degrees(math.atan((dema - old_dema) / 0.0001))

        long_trigger = pivot_buy or (
            self.take_every_supertrend_signal and normal_buy and self.pivot_trend == 1
        )
        short_trigger = pivot_sell or (
            self.take_every_supertrend_signal and normal_sell and self.pivot_trend == -1
        )
        long_filters = (
            (not self.use_ema_filter or (ema1 > ema2 > ema3))
            and (not self.use_dema_filter or close > dema)
            and (not self.use_dema_angle_filter or dema_angle >= self.dema_angle_threshold)
        )
        short_filters = (
            (not self.use_ema_filter or (ema1 < ema2 < ema3))
            and (not self.use_dema_filter or close < dema)
            and (not self.use_dema_angle_filter or dema_angle <= -self.dema_angle_threshold)
        )
        if previous_close is None or exit_atr is None:
            return None
        if long_trigger and long_filters:
            return self._decision(side="LONG", close=close, atr=exit_atr)
        if short_trigger and short_filters:
            return self._decision(side="SHORT", close=close, atr=exit_atr)
        return None

    def breakeven_crossed(self, *, side: str, entry_price: float) -> bool:
        """Return whether the normal SuperTrend crossed the open entry price."""
        if side == "LONG":
            return (
                self.normal_trend == 1
                and self.previous_normal_up is not None
                and self.normal_up is not None
                and self.previous_normal_up < entry_price <= self.normal_up
            )
        return (
            self.normal_trend == -1
            and self.previous_normal_down is not None
            and self.normal_down is not None
            and self.previous_normal_down > entry_price >= self.normal_down
        )

    def _decision(self, *, side: str, close: float, atr: float) -> SignalDecision:
        if side == "LONG":
            supertrend_stop = self.normal_up if self.normal_trend == 1 else None
            stop = supertrend_stop if self.stop_at_supertrend and supertrend_stop is not None else close - atr * self.stop_loss_atr_multiplier
            target = close + (close - stop) * (self.take_profit_atr_multiplier / self.stop_loss_atr_multiplier)
        else:
            supertrend_stop = self.normal_down if self.normal_trend == -1 else None
            stop = supertrend_stop if self.stop_at_supertrend and supertrend_stop is not None else close + atr * self.stop_loss_atr_multiplier
            target = close - (stop - close) * (self.take_profit_atr_multiplier / self.stop_loss_atr_multiplier)
        return SignalDecision(side=side, stop_price=stop, target_price=target)

    def _confirmed_pivots(self) -> tuple[float | None, float | None]:
        if len(self.pivot_window) < self.pivot_window.maxlen:
            return None, None
        bars = list(self.pivot_window)
        candidate_high, candidate_low = bars[self.pivot_period]
        pivot_high = candidate_high if candidate_high == max(value[0] for value in bars) else None
        pivot_low = candidate_low if candidate_low == min(value[1] for value in bars) else None
        return pivot_high, pivot_low

    def _update_pivot_supertrend(self, *, close: float, atr: float | None) -> None:
        if self.center is None or atr is None:
            return
        up = self.center - self.pivot_atr_factor * atr
        down = self.center + self.pivot_atr_factor * atr
        previous_up = self.pivot_up
        previous_down = self.pivot_down
        previous_trend = self.pivot_trend
        if previous_up is not None and self.previous_close is not None and self.previous_close > previous_up:
            up = max(up, previous_up)
        if previous_down is not None and self.previous_close is not None and self.previous_close < previous_down:
            down = min(down, previous_down)
        self.pivot_up = up
        self.pivot_down = down
        if previous_down is not None and close > previous_down:
            self.pivot_trend = 1
        elif previous_up is not None and close < previous_up:
            self.pivot_trend = -1
        else:
            self.pivot_trend = previous_trend

    def _update_normal_supertrend(
        self,
        *,
        high: float,
        low: float,
        close: float,
        atr: float | None,
    ) -> None:
        if atr is None:
            return
        source = (high + low) / 2.0
        up = source - self.supertrend_multiplier * atr
        down = source + self.supertrend_multiplier * atr
        previous_up = self.normal_up
        previous_down = self.normal_down
        previous_trend = self.normal_trend
        self.previous_normal_up = previous_up
        self.previous_normal_down = previous_down
        if previous_up is not None and self.previous_close is not None and self.previous_close > previous_up:
            up = max(up, previous_up)
        if previous_down is not None and self.previous_close is not None and self.previous_close < previous_down:
            down = min(down, previous_down)
        self.normal_up = up
        self.normal_down = down
        if previous_trend == -1 and previous_down is not None and close > previous_down:
            self.normal_trend = 1
        elif previous_trend == 1 and previous_up is not None and close < previous_up:
            self.normal_trend = -1
        else:
            self.normal_trend = previous_trend


class VillaDinamicPivotSupertrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 362920 execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    use_ema_filter: bool = False
    use_dema_angle_filter: bool = True
    use_dema_filter: bool = True
    take_every_supertrend_signal: bool = False
    stop_at_supertrend: bool = True
    two_step_take_profit: bool = False
    move_stop: bool = True
    stop_loss_atr_multiplier: PositiveFloat = 2.5
    take_profit_atr_multiplier: PositiveFloat = 4.0
    two_step_quantity_percent: PositiveInt = 50
    dema_angle_threshold: float = 0.0
    dema_angle_lookback: PositiveInt = 1
    pivot_period: PositiveInt = 2
    pivot_atr_factor: PositiveFloat = 3.0
    pivot_atr_period: PositiveInt = 9
    dema_length: PositiveInt = 200
    ema1_length: PositiveInt = 21
    ema2_length: PositiveInt = 50
    ema3_length: PositiveInt = 200
    supertrend_atr_period: PositiveInt = 21
    supertrend_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.513e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9e-05


class VillaDinamicPivotSupertrendStrategy(Strategy):
    """Trade FMZ 362920 from completed 15-minute bars.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy fixed quantity of
    1 contract maps to ``order_fraction`` at the median benchmark-window close. Entries
    happen only when flat with no pending orders. The source ATR/SuperTrend stop and
    take-profit are checked on completed bars; a hit cancels open orders and closes
    reduce-only, latched until flat with nothing pending. A restart with an open position
    and no recorded trade rebuilds the ATR stop/target from ``avg_px_open`` (or closes
    when ATR is not ready).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces fixed
    ``quantity``), protective-exit latch and restart stop rebuild.
    """

    def __init__(self, config: VillaDinamicPivotSupertrendStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_atr_multiplier < 0.1:
            raise ValueError("stop_loss_atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self.active_trade: ActiveTrade | None = None
        self._exit_pending = False

    def _new_signal(self) -> VillaDinamicPivotSupertrendSignal:
        return VillaDinamicPivotSupertrendSignal(
            use_ema_filter=self.config.use_ema_filter,
            use_dema_angle_filter=self.config.use_dema_angle_filter,
            use_dema_filter=self.config.use_dema_filter,
            take_every_supertrend_signal=self.config.take_every_supertrend_signal,
            stop_at_supertrend=self.config.stop_at_supertrend,
            stop_loss_atr_multiplier=self.config.stop_loss_atr_multiplier,
            take_profit_atr_multiplier=self.config.take_profit_atr_multiplier,
            dema_angle_threshold=self.config.dema_angle_threshold,
            dema_angle_lookback=self.config.dema_angle_lookback,
            pivot_period=self.config.pivot_period,
            pivot_atr_factor=self.config.pivot_atr_factor,
            pivot_atr_period=self.config.pivot_atr_period,
            dema_length=self.config.dema_length,
            ema1_length=self.config.ema1_length,
            ema2_length=self.config.ema2_length,
            ema3_length=self.config.ema3_length,
            supertrend_atr_period=self.config.supertrend_atr_period,
            supertrend_multiplier=self.config.supertrend_multiplier,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        decision = self.signal.update(high=high, low=low, close=close)
        if not allow_orders:
            return
        in_position = not self._is_flat()
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position and self.active_trade is None:
            # Restart (or lost state) with an open position: rebuild the source ATR
            # stop/target from the actual average fill, or close when that is impossible.
            self.active_trade = self._rebuild_trade()
            if self.active_trade is None:
                self._latch_exit(in_position)
                return
        if self.active_trade is not None:
            trade = self.active_trade
            if self.config.move_stop and self.signal.breakeven_crossed(
                side=trade.side,
                entry_price=trade.entry_price,
            ):
                trade.stop_price = trade.entry_price
            if protective_exit_hit(
                side=trade.side,
                high=high,
                low=low,
                stop_price=trade.stop_price,
                target_price=trade.target_price,
            ):
                self.active_trade = None
                self._latch_exit(in_position)
            return
        if not in_position and decision is not None and not self._has_pending_orders():
            self._enter(decision, entry_price=close)

    def _rebuild_trade(self) -> ActiveTrade | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        atr = self.signal.exit_atr.value
        if not positions or atr is None:
            return None
        avg = float(positions[0].avg_px_open)
        if avg <= 0.0:
            return None
        stop_distance = atr * self.config.stop_loss_atr_multiplier
        target_distance = atr * self.config.take_profit_atr_multiplier
        if self.portfolio.is_net_long(self.config.instrument_id):
            return ActiveTrade("LONG", avg, avg - stop_distance, avg + target_distance)
        return ActiveTrade("SHORT", avg, avg + stop_distance, avg - target_distance)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(
            self.config.instrument_id,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, decision: SignalDecision, *, entry_price: float) -> None:
        quantity = self._qty(entry_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if decision.side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        self.active_trade = ActiveTrade(
            side=decision.side,
            entry_price=entry_price,
            stop_price=decision.stop_price,
            target_price=decision.target_price,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
