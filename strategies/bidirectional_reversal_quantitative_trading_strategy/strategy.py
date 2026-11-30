from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return the raw stochastic value for one completed window."""
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and equal length")
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    """Return the Pine-compatible sticky 123 reversal state."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def volume_sma_state(*, volume: float, average: float, previous: int) -> int:
    """Return -1 above the volume SMA, 1 below it, or the prior state on equality."""
    if volume > average:
        return -1
    if volume < average:
        return 1
    return previous


def combined_signal(reversal: int, volume: int, trade_reverse: bool = False) -> int:
    """Return the agreed direction, with zero representing Pine close_all behavior."""
    signal = reversal if reversal == volume and reversal in (-1, 1) else 0
    return -signal if trade_reverse and signal != 0 else signal


class BidirectionalReversalQuantitativeTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    volume_sma_period: PositiveInt = 40
    trade_reverse: bool = False
    max_total_exposure_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 65


class BidirectionalReversalQuantitativeTradingStrategy(Strategy):
    """Daily 123 reversal and volume-SMA intersection strategy from FMZ 442504."""

    def __init__(self, config: BidirectionalReversalQuantitativeTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(int(config.stochastic_period), int(config.volume_sma_period), 3)
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_sma_period))
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._reversal_state = 0
        self._volume_state = 0
        self._pending_reversal: OrderSide | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(close)
        self._volumes.append(bar.volume.as_double())

        stochastic_period = int(self.config.stochastic_period)
        volume_period = int(self.config.volume_sma_period)
        if len(self._highs) < stochastic_period or len(self._volumes) < volume_period:
            return None

        highs = tuple(self._highs)[-stochastic_period:]
        lows = tuple(self._lows)[-stochastic_period:]
        raw_stoch = stochastic_value(close, highs, lows)
        if raw_stoch is None:
            return None
        self._raw_stoch.append(raw_stoch)
        if len(self._raw_stoch) < self.config.stochastic_k_smoothing:
            return None

        fast = sum(self._raw_stoch) / len(self._raw_stoch)
        self._fast_stoch.append(fast)
        if len(self._fast_stoch) < self.config.stochastic_d_period:
            return None

        slow = sum(self._fast_stoch) / len(self._fast_stoch)
        closes = (self._closes[-3], self._closes[-2], self._closes[-1])
        self._reversal_state = reversal123_state(
            closes,
            fast=fast,
            slow=slow,
            level=float(self.config.stochastic_level),
            previous=self._reversal_state,
        )
        volume_average = sum(self._volumes) / len(self._volumes)
        self._volume_state = volume_sma_state(
            volume=self._volumes[-1],
            average=volume_average,
            previous=self._volume_state,
        )
        signal = combined_signal(
            self._reversal_state,
            self._volume_state,
            self.config.trade_reverse,
        )
        if trade and not self._has_pending():
            self._rebalance(signal, close)
        return signal

    def _rebalance(self, desired: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if desired == 0:
            self._pending_reversal = None
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._pending_reversal is not None:
            if not self.portfolio.is_flat(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            side = self._pending_reversal
            self._pending_reversal = None
            expected = 1 if side == OrderSide.BUY else -1
            if desired == expected:
                self._enter(side, close)
                return
        if desired == 1:
            if is_short:
                self._pending_reversal = OrderSide.BUY
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif desired == -1:
            if is_long:
                self._pending_reversal = OrderSide.SELL
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bidirectional-reversal-quantitative-trading-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bidirectional-reversal-quantitative-trading-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._volumes.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._reversal_state = 0
        self._volume_state = 0
        self._pending_reversal = None
