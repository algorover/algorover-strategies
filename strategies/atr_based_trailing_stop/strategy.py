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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _SimpleMovingAverage:
    """Maintain a fixed-size arithmetic mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        if len(self._values) < self.period:
            return None
        return self._sum / self.period

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _PineAtr:
    """Reproduce Pine v4 ATR or the optional SMA of true range."""

    def __init__(self, period: int, use_wilder: bool) -> None:
        self.period = period
        self.use_wilder = use_wilder
        self.previous_close: float | None = None
        self._seed = _SimpleMovingAverage(period)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            # Pine ATR accepts the first high-low range, while its raw `tr` series is NA.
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


class _AtrTrailingStopState:
    """Carry ATR bands and emit Pine-compatible direction changes."""

    def __init__(self, atr_period: int, atr_multiplier: float, change_atr: bool) -> None:
        self.atr = _PineAtr(atr_period, use_wilder=change_atr)
        self.atr_multiplier = atr_multiplier
        self.previous_close: float | None = None
        self.up_band: float | None = None
        self.down_band: float | None = None
        self.trend = 1

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool, int, float | None, float | None]:
        """Return reversal signals, trend, and carried bands for one closed bar."""
        atr = self.atr.update(high, low, close)
        previous_trend = self.trend

        if atr is not None:
            source = (high + low) / 2.0
            raw_up = source - self.atr_multiplier * atr
            raw_down = source + self.atr_multiplier * atr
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

            if previous_trend == -1 and close > previous_down:
                self.trend = 1
            elif previous_trend == 1 and close < previous_up:
                self.trend = -1

        self.previous_close = close
        return (
            self.trend == 1 and previous_trend == -1,
            self.trend == -1 and previous_trend == 1,
            self.trend,
            self.up_band,
            self.down_band,
        )

    def reset(self) -> None:
        self.atr.reset()
        self.previous_close = None
        self.up_band = None
        self.down_band = None
        self.trend = 1


def _stop_was_crossed(
    *,
    is_long: bool,
    is_short: bool,
    high: float,
    low: float,
    up_band: float | None,
    down_band: float | None,
) -> bool:
    """Evaluate the source's band-based one-point stop on a completed bar."""
    if is_long and up_band is not None:
        return low <= up_band - 1.0
    if is_short and down_band is not None:
        return high >= down_band + 1.0
    return False


class ATRBasedTrailingStopConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    change_atr: bool = True
    warmup_days: PositiveInt = 30


class ATRBasedTrailingStop(Strategy):
    """Reverse on ATR trend changes and enforce the source's carried-band stops."""

    def __init__(self, config: ATRBasedTrailingStopConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _AtrTrailingStopState(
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
        buy_signal, sell_signal, _, up_band, down_band = self._update(bar)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if buy_signal and not is_long:
            self._reverse_or_enter(OrderSide.BUY, is_short, close)
        elif sell_signal and not is_short:
            self._reverse_or_enter(OrderSide.SELL, is_long, close)
        elif _stop_was_crossed(
            is_long=is_long,
            is_short=is_short,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            up_band=up_band,
            down_band=down_band,
        ):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(
        self,
        bar: Bar,
    ) -> tuple[bool, bool, int, float | None, float | None]:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _reverse_or_enter(self, side: OrderSide, has_opposite_position: bool, price: float) -> None:
        if has_opposite_position:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(side, price)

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
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-based-trailing-stop-f43a735a",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-based-trailing-stop-f43a735a",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
                "leverage": decision.leverage,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
