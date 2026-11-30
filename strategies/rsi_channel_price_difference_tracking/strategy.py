from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_above(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossover state for completed values."""
    return previous is not None and current > level and previous <= level


def crossed_below(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossunder state for completed values."""
    return previous is not None and current < level and previous >= level


def source_signals(
    *,
    close: float,
    high: float,
    low: float,
    previous_close_rsi: float | None,
    close_rsi: float,
    previous_high_rsi: float | None,
    high_rsi: float,
    previous_low_rsi: float | None,
    low_rsi: float,
    median_rsi: float,
    upper: float,
    lower: float,
    overbought: float,
    oversold: float,
    position_side: int,
) -> tuple[bool, bool, bool]:
    """Return source entry and exit decisions as (buy, sell, exit)."""
    median_price = (high + low) / 2.0
    buy = (
        position_side == 0
        and crossed_below(previous_close_rsi, close_rsi, overbought)
        and close < median_price
        and median_rsi > overbought
    )
    sell = (
        position_side == 0
        and crossed_above(previous_close_rsi, close_rsi, oversold)
        and close > median_price
        and median_rsi < oversold
    )
    close_buy = position_side > 0 and (
        crossed_above(previous_close_rsi, close_rsi, overbought)
        or crossed_below(previous_low_rsi, low_rsi, upper)
    )
    close_sell = position_side < 0 and (
        crossed_below(previous_close_rsi, close_rsi, oversold)
        or crossed_above(previous_high_rsi, high_rsi, lower)
    )
    return buy, sell, close_buy or close_sell


class _WeightedMovingAverage:
    """Maintain a fixed-size linearly weighted moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        denominator = self.period * (self.period + 1) / 2.0
        return sum(weight * item for weight, item in enumerate(self.values, start=1)) / denominator

    def reset(self) -> None:
        self.values.clear()


class _HullMovingAverage:
    """Apply the Pine v4 HMA formula to a completed numeric series."""

    def __init__(self, period: int) -> None:
        half_period = max(1, period // 2)
        root_period = max(1, int(sqrt(period) + 0.5))
        self.full = _WeightedMovingAverage(period)
        self.half = _WeightedMovingAverage(half_period)
        self.root = _WeightedMovingAverage(root_period)

    def update(self, value: float) -> float | None:
        full_value = self.full.update(value)
        half_value = self.half.update(value)
        if full_value is None or half_value is None:
            return None
        return self.root.update(2.0 * half_value - full_value)

    def reset(self) -> None:
        self.full.reset()
        self.half.reset()
        self.root.reset()


STRATEGY_SLUG = "rsi-channel-price-difference-tracking"


class RsiChannelPriceDifferenceTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 13
    upper: PositiveFloat = 55.0
    lower: PositiveFloat = 45.0
    overbought: PositiveFloat = 70.0
    oversold: PositiveFloat = 30.0
    hma_period: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186057
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.23


class RsiChannelPriceDifferenceTrackingStrategy(Strategy):
    """Bar-close implementation of FMZ strategy 435774.

    Entries are flat-only and go through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (the source's fixed one-unit trade size maps to
    ``order_fraction``). Source exits and the added ``stop_loss_pct`` loss exit (not in the
    source; percentage from the actual average entry price on completed bars) close
    reduce-only; the stop latches (cancel open orders, keep closing) until flat with
    nothing pending, and a net position without a strategy position record is closed the
    same way. The position side comes from the portfolio instead of a local fill counter.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, reduce-only exits,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RsiChannelPriceDifferenceTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.lower >= config.upper:
            raise ValueError("lower must be below upper")
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be below overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.rsi_close = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.rsi_high = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.rsi_low = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.rsi_median = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.hma_close = _HullMovingAverage(config.hma_period)
        self.hma_high = _HullMovingAverage(config.hma_period)
        self.hma_low = _HullMovingAverage(config.hma_period)
        self.hma_median = _HullMovingAverage(config.hma_period)
        self.previous_close_rsi: float | None = None
        self.previous_high_rsi: float | None = None
        self.previous_low_rsi: float | None = None
        self._exit_pending = False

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
            self._update_signal_state(data, position_side=0)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        position_side = 1 if is_long else -1 if is_short else 0
        decisions = self._update_signal_state(bar, position_side=position_side)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if decisions is None or self._has_pending():
            return
        buy, sell, exit_signal = decisions
        if exit_signal and in_position:
            self.close_all_positions(trade_id, reduce_only=True)
        elif in_position:
            return
        elif buy:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell:
            self._enter(OrderSide.SELL, bar.close.as_double())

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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _update_signal_state(self, bar: Bar, *, position_side: int) -> tuple[bool, bool, bool] | None:
        """Update four RSI-HMA streams and return decisions for a completed bar."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        median = (high + low) / 2.0
        raw_values = (close, high, low, median)
        rsi_indicators = (self.rsi_close, self.rsi_high, self.rsi_low, self.rsi_median)
        hma_indicators = (self.hma_close, self.hma_high, self.hma_low, self.hma_median)
        smoothed: list[float | None] = []
        for raw_value, rsi, hma in zip(raw_values, rsi_indicators, hma_indicators):
            rsi.update_raw(raw_value)
            smoothed.append(hma.update(rsi.value * 100.0) if rsi.initialized else None)

        if any(value is None for value in smoothed):
            return None
        close_rsi, high_rsi, low_rsi, median_rsi = (
            float(value) for value in smoothed if value is not None
        )
        decisions = source_signals(
            close=close,
            high=high,
            low=low,
            previous_close_rsi=self.previous_close_rsi,
            close_rsi=close_rsi,
            previous_high_rsi=self.previous_high_rsi,
            high_rsi=high_rsi,
            previous_low_rsi=self.previous_low_rsi,
            low_rsi=low_rsi,
            median_rsi=median_rsi,
            upper=self.config.upper,
            lower=self.config.lower,
            overbought=self.config.overbought,
            oversold=self.config.oversold,
            position_side=position_side,
        )
        self.previous_close_rsi = close_rsi
        self.previous_high_rsi = high_rsi
        self.previous_low_rsi = low_rsi
        return decisions

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                tags=["LONG" if side == OrderSide.BUY else "SHORT"],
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for rsi in (self.rsi_close, self.rsi_high, self.rsi_low, self.rsi_median):
            rsi.reset()
        for hma in (self.hma_close, self.hma_high, self.hma_low, self.hma_median):
            hma.reset()
        self.previous_close_rsi = None
        self.previous_high_rsi = None
        self.previous_low_rsi = None
        self._exit_pending = False
