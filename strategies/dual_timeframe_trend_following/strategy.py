from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    """Compute an EMA with Pine's SMA seed followed by its EMA recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, source: float) -> float | None:
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * source + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class PineAtr:
    """Compute Pine ATR as an RMA of true range with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._seed.clear()


def source_signals(
    *,
    chart_fast_ema: float | None,
    chart_slow_ema: float | None,
    hourly_fast_ema: float | None,
    hourly_slow_ema: float | None,
    short_trade_count: int,
    highest_close: float,
) -> tuple[bool, bool]:
    """Return the source long and short conditions without adding filters."""
    if None in (chart_fast_ema, chart_slow_ema, hourly_fast_ema, hourly_slow_ema):
        return False, False
    buy = chart_fast_ema > chart_slow_ema and hourly_fast_ema > hourly_slow_ema
    sell = (
        chart_fast_ema < chart_slow_ema
        and hourly_fast_ema < hourly_slow_ema
        and short_trade_count < 0.5 * highest_close
    )
    return buy, sell


def protective_exit_hit(
    *,
    is_long: bool,
    high: float,
    low: float,
    stop_price: float,
    limit_price: float,
) -> bool:
    """Evaluate the stop and limit placed from the preceding completed bar."""
    if is_long:
        return low <= stop_price or high >= limit_price
    return high >= stop_price or low <= limit_price


class DualTimeframeTrendFollowingConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ dual-timeframe trend-following strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 1.5
    take_profit_atr_multiplier: PositiveFloat = 3.0
    risk_percent: PositiveFloat = 2.0
    warmup_days: PositiveInt = 3


class DualTimeframeTrendFollowing(Strategy):
    """Trade the source EMA direction with ATR stop and take-profit levels.

    The FMZ source runs on one-hour bars and requests the same one-hour series
    for its so-called hourly indicators. Its variables labeled as daily use the
    chart series directly, so both EMA pairs intentionally receive each source
    bar. The source uses persistent conditions, not crossover events.
    """

    def __init__(self, config: DualTimeframeTrendFollowingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._chart_fast = PineEma(int(config.ema_fast_length))
        self._chart_slow = PineEma(int(config.ema_slow_length))
        self._hourly_fast = PineEma(int(config.ema_fast_length))
        self._hourly_slow = PineEma(int(config.ema_slow_length))
        self._atr = PineAtr(int(config.atr_length))
        self._closes: deque[float] = deque(maxlen=14)
        self._short_trade_count = 0
        self._stop_price: float | None = None
        self._limit_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_triggered(bar, is_long=is_long, is_short=is_short):
            if not self._has_pending_orders():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._update_signal(bar)
            return

        buy, sell, close, atr_value = self._update_signal(bar)
        if atr_value is not None:
            self._refresh_exit_levels(close, atr_value, is_long=is_long, is_short=is_short)

        if self._has_pending_orders() or atr_value is None:
            return
        if buy and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._refresh_exit_levels(close, atr_value, is_long=True, is_short=False)
        elif sell and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._refresh_exit_levels(close, atr_value, is_long=False, is_short=True)

    def _update_signal(self, bar: Bar) -> tuple[bool, bool, float, float | None]:
        close = bar.close.as_double()
        self._closes.append(close)
        chart_fast = self._chart_fast.update(close)
        chart_slow = self._chart_slow.update(close)
        hourly_fast = self._hourly_fast.update(close)
        hourly_slow = self._hourly_slow.update(close)
        atr_value = self._atr.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        buy, sell = source_signals(
            chart_fast_ema=chart_fast,
            chart_slow_ema=chart_slow,
            hourly_fast_ema=hourly_fast,
            hourly_slow_ema=hourly_slow,
            short_trade_count=self._short_trade_count,
            highest_close=max(self._closes),
        )
        if sell:
            self._short_trade_count += 1
        return buy, sell, close, atr_value

    def _refresh_exit_levels(
        self,
        close: float,
        atr_value: float,
        *,
        is_long: bool,
        is_short: bool,
    ) -> None:
        stop_distance = atr_value * float(self.config.stop_atr_multiplier)
        profit_distance = atr_value * float(self.config.take_profit_atr_multiplier)
        if is_long:
            self._stop_price = close - stop_distance
            self._limit_price = close + profit_distance
        elif is_short:
            self._stop_price = close + stop_distance
            self._limit_price = close - profit_distance

    def _exit_triggered(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if (
            not (is_long or is_short)
            or self._stop_price is None
            or self._limit_price is None
        ):
            return False
        return protective_exit_hit(
            is_long=is_long,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_price=self._stop_price,
            limit_price=self._limit_price,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        account = self.portfolio.account(self.config.instrument_id.venue)
        if account is None:
            return
        balance = account.balance_total(self.instrument.quote_currency)
        if balance is None:
            return
        source_quantity = balance.as_double() * float(self.config.risk_percent) / close
        try:
            quantity = self.instrument.make_qty(source_quantity, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._chart_fast.reset()
        self._chart_slow.reset()
        self._hourly_fast.reset()
        self._hourly_slow.reset()
        self._atr.reset()
        self._closes.clear()
        self._short_trade_count = 0
        self._stop_price = None
        self._limit_price = None
