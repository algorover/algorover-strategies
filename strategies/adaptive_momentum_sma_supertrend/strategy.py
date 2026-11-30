from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionOpened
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


class _SimpleMovingAverage:
    """Maintain a fixed-size arithmetic mean with Pine-style initialization."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    @property
    def value(self) -> float | None:
        if len(self._values) < self.period:
            return None
        return self._sum / self.period

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _PineAtr:
    """Calculate either Pine ATR (RMA of TR) or SMA of the `ta.tr` series."""

    def __init__(self, period: int, use_wilder: bool) -> None:
        self.period = period
        self.use_wilder = use_wilder
        self.previous_close: float | None = None
        self._seed = _SimpleMovingAverage(period)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low if self.use_wilder else None
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if true_range is None:
            return self.value

        if self.value is None:
            seeded = self._seed.update(true_range)
            if seeded is not None:
                self.value = seeded
        elif self.use_wilder:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        else:
            self.value = self._seed.update(true_range)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._seed.reset()
        self.value = None


class _SignalState:
    """Reproduce the source SMA crossover and carried-band SuperTrend state."""

    def __init__(
        self,
        sma_fast_period: int,
        sma_slow_period: int,
        atr_period: int,
        atr_multiplier: float,
        change_atr: bool,
    ) -> None:
        self.fast_sma = _SimpleMovingAverage(sma_fast_period)
        self.slow_sma = _SimpleMovingAverage(sma_slow_period)
        self.atr = _PineAtr(atr_period, use_wilder=change_atr)
        self.atr_multiplier = atr_multiplier
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.previous_close: float | None = None
        self.up_band: float | None = None
        self.down_band: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, int]:
        """Return long signal, short signal, and current trend for one closed bar."""
        fast = self.fast_sma.update(close)
        slow = self.slow_sma.update(close)
        atr = self.atr.update(high, low, close)

        if atr is not None:
            midpoint = (high + low) / 2.0
            raw_up = midpoint - self.atr_multiplier * atr
            raw_down = midpoint + self.atr_multiplier * atr
            previous_up = self.up_band if self.up_band is not None else raw_up
            previous_down = self.down_band if self.down_band is not None else raw_down

            if self.previous_close is not None and self.previous_close > previous_up:
                self.up_band = max(raw_up, previous_up)
            else:
                self.up_band = raw_up
            if self.previous_close is not None and self.previous_close < previous_down:
                self.down_band = min(raw_down, previous_down)
            else:
                self.down_band = raw_down

            if self.trend == -1 and close > previous_down:
                self.trend = 1
            elif self.trend == 1 and close < previous_up:
                self.trend = -1

        crossed_up = (
            fast is not None
            and slow is not None
            and self.previous_fast is not None
            and self.previous_slow is not None
            and fast > slow
            and self.previous_fast <= self.previous_slow
        )
        crossed_down = (
            fast is not None
            and slow is not None
            and self.previous_fast is not None
            and self.previous_slow is not None
            and fast < slow
            and self.previous_fast >= self.previous_slow
        )
        if fast is not None and slow is not None:
            self.previous_fast = fast
            self.previous_slow = slow
        self.previous_close = close
        return crossed_up and self.trend == 1, crossed_down and self.trend == -1, self.trend

    def reset(self) -> None:
        self.fast_sma.reset()
        self.slow_sma.reset()
        self.atr.reset()
        self.previous_fast = None
        self.previous_slow = None
        self.previous_close = None
        self.up_band = None
        self.down_band = None
        self.trend = 1


class AdaptiveMomentumSmaSupertrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_fast_period: PositiveInt = 20
    sma_slow_period: PositiveInt = 50
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    change_atr: bool = True
    take_profit_percent: PositiveFloat = 1.0
    order_fraction: PositiveFloat
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = None
    warmup_days: PositiveInt = 7


class AdaptiveMomentumSmaSupertrend(Strategy):
    """Trade confirmed SMA crosses and exit each position at a fixed profit target."""

    def __init__(self, config: AdaptiveMomentumSmaSupertrendConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            sma_fast_period=config.sma_fast_period,
            sma_slow_period=config.sma_slow_period,
            atr_period=config.atr_period,
            atr_multiplier=config.atr_multiplier,
            change_atr=config.change_atr,
        )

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal, _ = self._update(bar)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and not is_long:
            self._reverse_or_enter(OrderSide.BUY, is_short, bar.close.as_double())
        elif short_signal and not is_short:
            self._reverse_or_enter(OrderSide.SELL, is_long, bar.close.as_double())

    def _update(self, bar: Bar) -> tuple[bool, bool, int]:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reverse_or_enter(self, side: OrderSide, has_opposite_position: bool, price: float) -> None:
        if has_opposite_position:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except (OrderSizingError, ValueError) as exc:
            if isinstance(exc, OrderSizingError):
                emit_order_sizing_rejection(
                    strategy_slug="adaptive-momentum-sma-supertrend",
                    error=exc,
                    instrument_id=str(self.config.instrument_id),
                )
            return
        emit_order_sizing_approved(
            strategy_slug="adaptive-momentum-sma-supertrend",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_position_opened(self, event: PositionOpened) -> None:
        """Place the source percentage take-profit from the actual average entry."""
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        fraction = self.config.take_profit_percent / 100.0
        average_price = float(event.avg_px_open)
        if event.entry == OrderSide.BUY:
            exit_side = OrderSide.SELL
            target = average_price * (1.0 + fraction)
        else:
            exit_side = OrderSide.BUY
            target = average_price * (1.0 - fraction)
        try:
            price = self.instrument.make_price(target)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=event.quantity,
                price=price,
                reduce_only=True,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
