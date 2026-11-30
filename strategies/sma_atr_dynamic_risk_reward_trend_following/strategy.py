from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


STRATEGY_SLUG = "sma-atr-dynamic-risk-reward-trend-following"


class RollingSma:
    """Calculate a simple moving average from closed-bar values."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0
        self.value: float | None = None

    def update(self, value: float) -> None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        self.value = self._sum / self.period if len(self._values) == self.period else None

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0
        self.value = None


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


@dataclass(frozen=True)
class SignalSnapshot:
    """Return the closed-bar entry side and the four active exit levels."""

    entry_side: PositionSide
    risk_reward_ratio: float
    long_stop: float
    long_target: float
    short_stop: float
    short_target: float


class SmaAtrSignal:
    """Preserve the source SMA crossovers, Wilder ATR, and dynamic reward ratio."""

    def __init__(
        self,
        *,
        short_period: int,
        medium_period: int,
        long_period: int,
        atr_length: int,
        atr_multiplier: float,
    ) -> None:
        if not short_period < medium_period < long_period:
            raise ValueError("SMA periods must be strictly increasing")
        if atr_multiplier <= 0.0:
            raise ValueError("atr_multiplier must be positive")
        self.short_sma = RollingSma(short_period)
        self.medium_sma = RollingSma(medium_period)
        self.long_sma = RollingSma(long_period)
        self.atr = WilderAtr(atr_length)
        self.atr_multiplier = atr_multiplier
        self._previous_short: float | None = None
        self._previous_medium: float | None = None
        self._previous_long: float | None = None

    def update(self, *, high: float, low: float, close: float) -> SignalSnapshot | None:
        self.short_sma.update(close)
        self.medium_sma.update(close)
        self.long_sma.update(close)
        self.atr.update(high, low, close)
        short = self.short_sma.value
        medium = self.medium_sma.value
        long = self.long_sma.value
        if short is None or medium is None or long is None or self.atr.value is None:
            self._remember(short, medium, long)
            return None

        cross_up_medium = self._crossed_up(short, medium, self._previous_short, self._previous_medium)
        cross_down_medium = self._crossed_down(short, medium, self._previous_short, self._previous_medium)
        cross_up_long = self._crossed_up(short, long, self._previous_short, self._previous_long)
        cross_down_long = self._crossed_down(short, long, self._previous_short, self._previous_long)
        entry_side: PositionSide = 0
        if cross_up_medium and close > long:
            entry_side = 1
        elif cross_down_medium and close < long:
            entry_side = -1

        risk_reward_ratio = (
            6.0
            if cross_up_medium or cross_down_medium or cross_up_long or cross_down_long
            else 2.0
        )
        atr = self.atr.value * self.atr_multiplier
        snapshot = SignalSnapshot(
            entry_side=entry_side,
            risk_reward_ratio=risk_reward_ratio,
            long_stop=low - atr,
            long_target=close + atr * risk_reward_ratio,
            short_stop=high + atr,
            short_target=close - atr * risk_reward_ratio,
        )
        self._remember(short, medium, long)
        return snapshot

    @staticmethod
    def _crossed_up(
        current_left: float,
        current_right: float,
        previous_left: float | None,
        previous_right: float | None,
    ) -> bool:
        return (
            previous_left is not None
            and previous_right is not None
            and current_left > current_right
            and previous_left <= previous_right
        )

    @staticmethod
    def _crossed_down(
        current_left: float,
        current_right: float,
        previous_left: float | None,
        previous_right: float | None,
    ) -> bool:
        return (
            previous_left is not None
            and previous_right is not None
            and current_left < current_right
            and previous_left >= previous_right
        )

    def _remember(
        self,
        short: float | None,
        medium: float | None,
        long: float | None,
    ) -> None:
        self._previous_short = short
        self._previous_medium = medium
        self._previous_long = long

    def reset(self) -> None:
        self.short_sma.reset()
        self.medium_sma.reset()
        self.long_sma.reset()
        self.atr.reset()
        self._previous_short = None
        self._previous_medium = None
        self._previous_long = None



def exit_touched(
    *,
    side: PositionSide,
    bar_open: float,
    high: float,
    low: float,
    snapshot: SignalSnapshot | None,
) -> bool:
    """Return whether the prior bar's stop or target was crossed by this bar."""
    if snapshot is None or side == 0:
        return False
    if side == 1:
        return low <= snapshot.long_stop or high >= snapshot.long_target
    return high >= snapshot.short_stop or low <= snapshot.short_target


class SmaAtrDynamicRiskRewardTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric behavior from FMZ 486571."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_short_period: PositiveInt = 7
    sma_medium_period: PositiveInt = 25
    sma_long_period: PositiveInt = 99
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.33e-05


class SmaAtrDynamicRiskRewardTrendFollowingStrategy(Strategy):
    """Trade the source's hourly SMA crossovers with dynamic ATR exits.

    Strategy Refactor V3 (2026-09-26): the source fixed 1 HYPE order is mapped to
    ``leverage x order_fraction`` of initial capital (leverage 10, median daily
    HYPEUSDT close 61.133 over the benchmark window 2026-05-22..2026-08-20) and every
    opening order goes through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source one-order reversal (open quantity plus the
    configured quantity) is replaced by a reduce-only close first; the new side opens only
    in ``on_position_closed`` once flat with nothing pending. The source dynamic ATR
    stop/target is re-anchored every bar and stays a signal exit; the added
    ``stop_loss_pct`` (not in the source) is the loss exit: a completed bar beyond it from
    the actual average entry cancels orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: SmaAtrDynamicRiskRewardTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal = SmaAtrSignal(
            short_period=config.sma_short_period,
            medium_period=config.sma_medium_period,
            long_period=config.sma_long_period,
            atr_length=config.atr_length,
            atr_multiplier=config.atr_multiplier,
        )
        self._active_exit: SignalSnapshot | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if not allow_orders:
            snapshot = self.signal.update(high=high, low=low, close=close)
            if snapshot is not None:
                self._active_exit = snapshot
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        current_side = self._current_side()
        in_position = current_side != 0
        stop_hit = in_position and self._stop_hit(bar, is_long=current_side == 1)
        touched = exit_touched(
            side=current_side,
            bar_open=bar.open.as_double(),
            high=high,
            low=low,
            snapshot=self._active_exit,
        )
        snapshot = self.signal.update(high=high, low=low, close=close)
        if self._exit_pending or stop_hit:
            self._active_exit = None
            if self._latch_exit(in_position):
                return
            current_side = 0
            in_position = False
        elif touched:
            # Source dynamic stop/target from the prior bar: reduce-only close, no entry this bar.
            self._active_exit = None
            self.close_all_positions(iid, reduce_only=True)
            return
        if snapshot is None:
            return
        self._active_exit = snapshot
        if snapshot.entry_side == 0 or snapshot.entry_side == current_side:
            return
        side = OrderSide.BUY if snapshot.entry_side == 1 else OrderSide.SELL
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            if not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, close)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._active_exit = None
        self._exit_pending = False
        self._deferred_entry = None
