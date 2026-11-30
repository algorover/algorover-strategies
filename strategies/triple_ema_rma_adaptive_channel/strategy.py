from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SignalSide = Literal[-1, 0, 1]


class ExponentialMovingAverage:
    """Calculate the source EMA recursively from the first observation."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._alpha = 2.0 / (period + 1.0)

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
            return
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value

    def reset(self) -> None:
        self.value = None


class WilderMovingAverage:
    """Calculate Pine RMA with an SMA seed and Wilder updates."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = ((self.period - 1) * self.value + value) / self.period

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class AverageTrueRange:
    """Calculate Pine ATR as a Wilder average of true range."""

    def __init__(self, period: int) -> None:
        self._average = WilderMovingAverage(period)
        self.value: float | None = None
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, *, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        self._average.update(true_range)
        self.value = self._average.value

    def reset(self) -> None:
        self._average.reset()
        self.value = None
        self._previous_close = None


def source_entry_signal(
    *,
    close: float,
    ema: float,
    rma: float,
    atr: float,
    ema_multiplier: float,
    rma_multiplier: float,
) -> SignalSide:
    """Return the source entry side, with its earlier long branch taking precedence."""
    ema_upper = ema + atr * ema_multiplier
    ema_lower = ema - atr * ema_multiplier
    rma_upper = rma + atr * rma_multiplier
    rma_lower = rma - atr * rma_multiplier
    if close > ema_upper or close > rma_upper:
        return 1
    if close < ema_lower or close < rma_lower:
        return -1
    return 0


def crossed_above(
    *, previous_left: float, previous_right: float, left: float, right: float
) -> bool:
    """Return Pine crossover semantics for current and previous series values."""
    return left > right and previous_left <= previous_right


def crossed_below(
    *, previous_left: float, previous_right: float, left: float, right: float
) -> bool:
    """Return Pine crossunder semantics for current and previous series values."""
    return left < right and previous_left >= previous_right


def source_exit_signal(
    *,
    side: SignalSide,
    previous_high: float,
    previous_low: float,
    previous_reference_open: float,
    high: float,
    low: float,
    reference_open: float,
) -> bool:
    """Return whether the source exits the active side on its prior-open cross."""
    if side == 1:
        return crossed_above(
            previous_left=previous_low,
            previous_right=previous_reference_open,
            left=low,
            right=reference_open,
        )
    if side == -1:
        return crossed_below(
            previous_left=previous_high,
            previous_right=previous_reference_open,
            left=high,
            right=reference_open,
        )
    return False


def source_position_size(
    *, equity: float, risk_percent: float, entry_price: float, stop_price: float
) -> float | None:
    """Return source risk-sized quantity, or none when entry and stop coincide."""
    distance = abs(entry_price - stop_price)
    if distance == 0.0:
        return None
    return equity * risk_percent / 100.0 / distance


class TripleEmaRmaAdaptiveChannelStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 489654."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 3
    ema_multiplier: PositiveFloat = 1.5
    rma_period: PositiveInt = 3
    rma_multiplier: PositiveFloat = 1.0
    atr_period: PositiveInt = 3
    risk_percent: PositiveFloat = 0.5
    warmup_days: PositiveInt = 7
    trade_start_ns: PositiveInt = 1


class TripleEmaRmaAdaptiveChannelStrategy(Strategy):
    """Daily EMA and RMA channel breakout strategy with source-defined exits."""

    def __init__(self, config: TripleEmaRmaAdaptiveChannelStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.rma = WilderMovingAverage(config.rma_period)
        self.atr = AverageTrueRange(config.atr_period)
        self._previous_open: float | None = None
        self._previous_reference_open: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._position_side: SignalSide = 0
        self._stop_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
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
        current_open = bar.open.as_double()
        reference_open = self._previous_open
        self.ema.update(close)
        self.rma.update(close)
        self.atr.update(high=high, low=low, close=close)

        side = self._current_side()
        if side != self._position_side:
            self._position_side = side
            if side == 0:
                self._stop_price = None

        if allow_orders and not self._has_inflight_orders():
            if side != 0 and self._must_exit(
                side=side,
                high=high,
                low=low,
                reference_open=reference_open,
            ):
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif side == 0 and self._indicators_initialized():
                self._enter_from_signal(bar_open=current_open, close=close)

        self._previous_reference_open = reference_open
        self._previous_open = current_open
        self._previous_high = high
        self._previous_low = low

    def _must_exit(
        self, *, side: SignalSide, high: float, low: float, reference_open: float | None
    ) -> bool:
        """Apply the source stop before its close-based prior-open exit."""
        if self._stop_price is not None:
            if side == 1 and low <= self._stop_price:
                return True
            if side == -1 and high >= self._stop_price:
                return True
        if (
            reference_open is None
            or self._previous_reference_open is None
            or self._previous_high is None
            or self._previous_low is None
        ):
            return False
        return source_exit_signal(
            side=side,
            previous_high=self._previous_high,
            previous_low=self._previous_low,
            previous_reference_open=self._previous_reference_open,
            high=high,
            low=low,
            reference_open=reference_open,
        )

    def _indicators_initialized(self) -> bool:
        return self.ema.initialized and self.rma.initialized and self.atr.initialized

    def _enter_from_signal(self, *, bar_open: float, close: float) -> None:
        assert self.ema.value is not None
        assert self.rma.value is not None
        assert self.atr.value is not None
        side = source_entry_signal(
            close=close,
            ema=self.ema.value,
            rma=self.rma.value,
            atr=self.atr.value,
            ema_multiplier=self.config.ema_multiplier,
            rma_multiplier=self.config.rma_multiplier,
        )
        if side == 0:
            return
        equity = self._account_equity()
        if equity is None:
            self.log.warning("Account equity is unavailable")
            return
        raw_quantity = source_position_size(
            equity=equity,
            risk_percent=self.config.risk_percent,
            entry_price=close,
            stop_price=bar_open,
        )
        if raw_quantity is None:
            return
        if self._submit_market(side, raw_quantity):
            self._stop_price = bar_open

    def _account_equity(self) -> float | None:
        """Return total quote-currency balance used by the source risk formula."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            return None
        balance = account.balance_total(self.instrument.quote_currency)
        return None if balance is None else balance.as_double()

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_market(self, side: SignalSide, raw_quantity: float) -> bool:
        """Submit one market entry after applying instrument quantity precision."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Quantity violates instrument precision")
            return False
        if quantity.as_double() <= 0.0:
            self.log.warning("Quantity rounds to zero")
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.rma.reset()
        self.atr.reset()
        self._previous_open = None
        self._previous_reference_open = None
        self._previous_high = None
        self._previous_low = None
        self._position_side = 0
        self._stop_price = None
