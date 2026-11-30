from __future__ import annotations

from collections import deque
from datetime import UTC, datetime, timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class _SimpleMovingAverage:
    """Maintain a fixed-size arithmetic mean with Pine-style initialization."""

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
    """Calculate Pine ATR or the source alternative SMA of true range."""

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
            self.value = self._seed.update(true_range)
        elif self.use_wilder:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        else:
            self.value = self._seed.update(true_range)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._seed.reset()
        self.value = None


class _TrendSignal:
    """Reproduce the carried ATR bands and emit only bearish-to-bullish flips."""

    def __init__(self, atr_period: int, atr_multiplier: float, change_atr: bool) -> None:
        self.atr = _PineAtr(atr_period, use_wilder=change_atr)
        self.atr_multiplier = atr_multiplier
        self.previous_close: float | None = None
        self.up_band: float | None = None
        self.down_band: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[bool, int]:
        """Return the source long signal and current trend for one closed bar."""
        previous_trend = self.trend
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

        self.previous_close = close
        return self.trend == 1 and previous_trend == -1, self.trend

    def reset(self) -> None:
        self.atr.reset()
        self.previous_close = None
        self.up_band = None
        self.down_band = None
        self.trend = 1


class AtrMultiTrendFollowingConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    change_atr: bool = True
    take_profit_percent: PositiveFloat = 5.0
    stop_loss_percent: PositiveFloat = 2.0
    from_year: PositiveInt = 2018
    from_month: PositiveInt = 9
    from_day: PositiveInt = 1
    to_year: PositiveInt = 9999
    to_month: PositiveInt = 1
    to_day: PositiveInt = 1
    warmup_days: PositiveInt = 14


class AtrMultiTrendFollowing(Strategy):
    """Enter long on bullish ATR trend flips and manage a percentage bracket."""

    def __init__(self, config: AtrMultiTrendFollowingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _TrendSignal(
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
        long_signal, _ = self._update(bar)
        if not long_signal or not self._in_trading_window(bar.ts_event):
            return
        if self._has_pending() or self.portfolio.is_net_long(self.config.instrument_id):
            return
        self._enter_long()

    def _update(self, bar: Bar) -> tuple[bool, int]:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _in_trading_window(self, timestamp_ns: int) -> bool:
        current = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=UTC)
        current_date = (current.year, current.month, current.day)
        start_date = (self.config.from_year, self.config.from_month, self.config.from_day)
        end_date = (self.config.to_year, self.config.to_month, self.config.to_day)
        return start_date <= current_date <= end_date

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self) -> None:
        assert self.instrument is not None
        quantity = self._qty(self._last_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    @property
    def _last_price(self) -> float:
        return float(self._signals.previous_close or 0.0)

    def _qty(self, price: float):
        assert self.instrument is not None
        equity, gross, reserved = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None), min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="atr-multi-trend-following", error=exc, instrument_id=str(self.config.instrument_id)); return None
        emit_order_sizing_approved(strategy_slug="atr-multi-trend-following", instrument_id=str(self.config.instrument_id), context={"quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_position_opened(self, event: PositionOpened) -> None:
        """Place both source exits from the actual average entry price."""
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        average_price = float(event.avg_px_open)
        take_profit = average_price * (1.0 + self.config.take_profit_percent / 100.0)
        stop_loss = average_price * (1.0 - self.config.stop_loss_percent / 100.0)
        try:
            take_profit_price = self.instrument.make_price(take_profit)
            stop_loss_price = self.instrument.make_price(stop_loss)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=event.quantity,
                price=take_profit_price,
                reduce_only=True,
            ),
        )
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=event.quantity,
                trigger_price=stop_loss_price,
                reduce_only=True,
            ),
        )

    def on_position_closed(self, event: PositionClosed) -> None:
        """Cancel the unfilled sibling exit after either bracket side closes."""
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
