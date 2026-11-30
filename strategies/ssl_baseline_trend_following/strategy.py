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


class _SeededAverage:
    """Pine-compatible average seeded by an initial simple average."""

    def __init__(self, length: int, *, rma: bool = False) -> None:
        self.length = length
        self.alpha = (1.0 / length) if rma else (2.0 / (length + 1.0))
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


def true_range(high: float, low: float, previous_close: float | None) -> float:
    """Return TradingView true range, falling back to the current range."""
    if previous_close is None:
        return high - low
    return max(high - low, abs(high - previous_close), abs(low - previous_close))


def channel_signal(
    *, close: float, baseline: float, range_average: float, multiplier: float
) -> int:
    """Return 1 above the upper channel, -1 below the lower channel, else 0."""
    offset = range_average * multiplier
    if close > baseline + offset:
        return 1
    if close < baseline - offset:
        return -1
    return 0


def stop_distance(
    *,
    stop_type: str,
    close: float,
    atr: float,
    atr_multiplier: float,
    stop_percent: float,
    recent_low: float,
    recent_high: float,
    is_long: bool,
) -> float:
    """Calculate the source stop distance at the entry signal close."""
    if stop_type == "ATR":
        return atr * atr_multiplier
    if stop_type == "Percent":
        return close * stop_percent / 100.0
    if stop_type == "Previous LL / HH":
        anchor = recent_low if is_long else recent_high
        return abs(close - anchor)
    raise ValueError(f"Unsupported stop_type: {stop_type}")


def protective_exit_hit(
    *,
    high: float,
    low: float,
    entry: float,
    stop: float,
    target: float,
    is_long: bool,
) -> bool:
    """Evaluate the fixed stop and target against a completed bar."""
    if is_long:
        return low <= entry - stop or high >= entry + target
    return high >= entry + stop or low <= entry - target


class SslBaselineTrendFollowingConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ SSL baseline trend-following strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    baseline_length: PositiveInt = 30
    channel_multiplier: PositiveFloat = 0.2
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 4.0
    stop_percent: PositiveFloat = 3.0
    stop_lookback: PositiveInt = 30
    risk_reward: PositiveFloat = 2.0
    account_risk_percent: PositiveFloat = 1.0
    stop_type: str = "ATR"
    use_true_range: bool = True
    warmup_days: PositiveInt = 7


class SslBaselineTrendFollowing(Strategy):
    """Follow closes outside an EMA baseline channel in both directions.

    A bullish channel break enters or maintains a long position, while a
    bearish break enters or reverses short. Stop distance is frozen when the
    entry signal occurs, and the target is the configured multiple of risk.
    """

    def __init__(self, config: SslBaselineTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.account_risk_percent > 100.0:
            raise ValueError("account_risk_percent must be <= 100")
        if config.stop_type not in {"ATR", "Percent", "Previous LL / HH"}:
            raise ValueError(f"Unsupported stop_type: {config.stop_type}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._baseline = _SeededAverage(config.baseline_length)
        self._range_average = _SeededAverage(config.baseline_length)
        self._atr = _SeededAverage(config.atr_length, rma=True)
        self._lows: deque[float] = deque(maxlen=config.stop_lookback)
        self._highs: deque[float] = deque(maxlen=config.stop_lookback)
        self._previous_close: float | None = None
        self._entry_stop = 0.0
        self._entry_target = 0.0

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._update_indicators(bar)
        if not self._ready() or self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            entry = self._average_entry()
            if entry is not None and protective_exit_hit(
                high=high,
                low=low,
                entry=entry,
                stop=self._entry_stop,
                target=self._entry_target,
                is_long=is_long,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_stop = self._entry_target = 0.0
                return

        signal = channel_signal(
            close=close,
            baseline=self._baseline.value or close,
            range_average=self._range_average.value or 0.0,
            multiplier=float(self.config.channel_multiplier),
        )
        if signal == 0 or (signal > 0 and is_long) or (signal < 0 and is_short):
            return

        distance = stop_distance(
            stop_type=self.config.stop_type,
            close=close,
            atr=self._atr.value or 0.0,
            atr_multiplier=float(self.config.atr_multiplier),
            stop_percent=float(self.config.stop_percent),
            recent_low=min(self._lows),
            recent_high=max(self._highs),
            is_long=signal > 0,
        )
        if distance <= 0.0:
            return
        target = distance * float(self.config.risk_reward)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(OrderSide.BUY if signal > 0 else OrderSide.SELL, close, distance, target)

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        range_value = (
            true_range(high, low, self._previous_close)
            if self.config.use_true_range
            else high - low
        )
        self._baseline.update(close)
        self._range_average.update(range_value)
        self._atr.update(true_range(high, low, self._previous_close))
        self._lows.append(low)
        self._highs.append(high)
        self._previous_close = close

    def _ready(self) -> bool:
        return (
            self._baseline.initialized
            and self._range_average.initialized
            and self._atr.initialized
            and len(self._lows) == self.config.stop_lookback
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float, stop: float, target: float) -> None:
        quantity = self._quantity(price, stop)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        self._entry_stop = stop
        self._entry_target = target

    def _quantity(self, price: float, stop: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            return None
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            return None
        risk_amount = balance.as_double() * float(self.config.account_risk_percent) / 100.0
        raw = risk_amount / (stop * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._baseline.reset()
        self._range_average.reset()
        self._atr.reset()
        self._lows.clear()
        self._highs.clear()
        self._previous_close = None
        self._entry_stop = self._entry_target = 0.0
