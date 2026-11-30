"""Triple-pattern oscillation strategy migrated from FMZ PineScript 429969."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class SignalSnapshot:
    """Return the current indicator states used by the entry and exit flow."""

    direction: int
    previous_direction: int
    ssl_upper: float
    ssl_lower: float
    qqe_long: bool
    qqe_short: bool

    @property
    def long_flip(self) -> bool:
        return self.previous_direction >= 0 and self.direction <= 0

    @property
    def short_flip(self) -> bool:
        return self.previous_direction <= 0 and self.direction >= 0


def _ema(values: list[float | None], period: int) -> list[float | None]:
    """Return a Pine-compatible recursive EMA while preserving missing values."""
    result: list[float | None] = []
    current: float | None = None
    alpha = 2.0 / (period + 1.0)
    for value in values:
        if value is None:
            result.append(current)
            continue
        current = value if current is None else alpha * value + (1.0 - alpha) * current
        result.append(current)
    return result


def _rma(values: list[float | None], period: int) -> list[float | None]:
    """Return Wilder's moving average used by ATR and RSI."""
    result: list[float | None] = []
    seed: list[float] = []
    current: float | None = None
    for value in values:
        if value is None:
            result.append(None)
            continue
        if current is None:
            seed.append(value)
            if len(seed) < period:
                result.append(None)
                continue
            current = sum(seed[-period:]) / period
        else:
            current = (current * (period - 1) + value) / period
        result.append(current)
    return result


def _true_ranges(highs: list[float], lows: list[float], closes: list[float]) -> list[float]:
    ranges: list[float] = []
    for index, (high, low) in enumerate(zip(highs, lows)):
        if index == 0:
            ranges.append(high - low)
        else:
            previous_close = closes[index - 1]
            ranges.append(max(high - low, abs(high - previous_close), abs(low - previous_close)))
    return ranges


def _rsi(closes: list[float], period: int) -> list[float | None]:
    changes: list[float | None] = [None]
    changes.extend(closes[index] - closes[index - 1] for index in range(1, len(closes)))
    gains = [None if change is None else max(change, 0.0) for change in changes]
    losses = [None if change is None else max(-change, 0.0) for change in changes]
    average_gains = _rma(gains, period)
    average_losses = _rma(losses, period)
    result: list[float | None] = []
    for gain, loss in zip(average_gains, average_losses):
        if gain is None or loss is None:
            result.append(None)
        elif loss == 0.0:
            result.append(100.0 if gain > 0.0 else 50.0)
        else:
            result.append(100.0 - 100.0 / (1.0 + gain / loss))
    return result


def _rolling_sma(values: list[float | None], period: int) -> list[float | None]:
    result: list[float | None] = []
    for index in range(len(values)):
        window = values[max(0, index - period + 1) : index + 1]
        result.append(sum(window) / period if len(window) == period and all(value is not None for value in window) else None)
    return result


def _rolling_std(values: list[float | None], period: int) -> list[float | None]:
    result: list[float | None] = []
    for index in range(len(values)):
        window = values[max(0, index - period + 1) : index + 1]
        if len(window) < period or any(value is None for value in window):
            result.append(None)
            continue
        numeric = [float(value) for value in window if value is not None]
        mean = sum(numeric) / period
        result.append(sqrt(sum((value - mean) ** 2 for value in numeric) / period))
    return result


def _supertrend(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int,
    factor: float,
) -> list[int]:
    """Return Pine direction values, where -1 is bullish and 1 is bearish."""
    atr_values = _rma([float(value) for value in _true_ranges(highs, lows, closes)], period)
    directions: list[int] = []
    upper_bands: list[float | None] = []
    lower_bands: list[float | None] = []
    trend_lines: list[float | None] = []
    for index, atr in enumerate(atr_values):
        if atr is None:
            directions.append(1)
            upper_bands.append(None)
            lower_bands.append(None)
            trend_lines.append(None)
            continue
        middle = (highs[index] + lows[index]) / 2.0
        basic_upper = middle + factor * atr
        basic_lower = middle - factor * atr
        previous_upper = upper_bands[index - 1] if index else None
        previous_lower = lower_bands[index - 1] if index else None
        previous_close = closes[index - 1] if index else closes[index]
        upper = basic_upper if previous_upper is None or basic_upper < previous_upper or previous_close > previous_upper else previous_upper
        lower = basic_lower if previous_lower is None or basic_lower > previous_lower or previous_close < previous_lower else previous_lower
        previous_trend = trend_lines[index - 1] if index else None
        if previous_trend is None:
            direction = 1
        elif previous_upper is not None and previous_trend == previous_upper:
            direction = -1 if closes[index] > upper else 1
        else:
            direction = 1 if closes[index] < lower else -1
        directions.append(direction)
        upper_bands.append(upper)
        lower_bands.append(lower)
        trend_lines.append(lower if direction == -1 else upper)
    return directions


def _qqe_bands(
    closes: list[float],
    rsi_period: int,
    smoothing: int,
    factor: float,
) -> tuple[list[float | None], list[float | None]]:
    rsi_ma = _ema(_rsi(closes, rsi_period), smoothing)
    changes: list[float | None] = [None]
    for index in range(1, len(rsi_ma)):
        current, previous = rsi_ma[index], rsi_ma[index - 1]
        changes.append(None if current is None or previous is None else abs(current - previous))
    wilders_period = rsi_period * 2 - 1
    dar = _ema(_ema(changes, wilders_period), wilders_period)
    dar = [None if value is None else value * factor for value in dar]
    long_band: float | None = None
    short_band: float | None = None
    trend = 1
    trend_lines: list[float | None] = []
    for index, (rsi_value, delta) in enumerate(zip(rsi_ma, dar)):
        if rsi_value is None or delta is None:
            trend_lines.append(None)
            continue
        new_long = rsi_value - delta
        new_short = rsi_value + delta
        previous_rsi = rsi_ma[index - 1] if index else None
        previous_long, previous_short = long_band, short_band
        if previous_long is not None and previous_rsi is not None and previous_rsi > previous_long and rsi_value > previous_long:
            long_band = max(previous_long, new_long)
        else:
            long_band = new_long
        if previous_short is not None and previous_rsi is not None and previous_rsi < previous_short and rsi_value < previous_short:
            short_band = min(previous_short, new_short)
        else:
            short_band = new_short
        cross_up = previous_short is not None and previous_rsi is not None and previous_rsi <= previous_short and rsi_value > previous_short
        cross_down = previous_long is not None and previous_rsi is not None and previous_long <= previous_rsi and long_band > rsi_value
        trend = 1 if cross_up else -1 if cross_down else trend
        trend_lines.append(long_band if trend == 1 else short_band)
    return rsi_ma, trend_lines


def calculate_signal_snapshot(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    supertrend_atr_length: int = 10,
    supertrend_factor: float = 3.0,
    ssl_length: int = 30,
    ssl_channel_multiplier: float = 0.2,
    qqe_rsi_length: int = 6,
    qqe_smoothing: int = 5,
    qqe_factor: float = 3.0,
    bollinger_length: int = 50,
    bollinger_multiplier: float = 0.35,
    qqe2_rsi_length: int = 6,
    qqe2_smoothing: int = 5,
    qqe2_factor: float = 1.61,
    qqe2_threshold: float = 3.0,
) -> SignalSnapshot | None:
    """Calculate the final-bar signal state without accessing the trading engine."""
    if len(closes) < max(ssl_length, bollinger_length, supertrend_atr_length) + 2:
        return None
    directions = _supertrend(highs, lows, closes, supertrend_atr_length, supertrend_factor)
    baseline = _ema([float(value) for value in closes], ssl_length)
    range_average = _ema([float(value) for value in _true_ranges(highs, lows, closes)], ssl_length)
    first_rsi_ma, first_trend = _qqe_bands(closes, qqe_rsi_length, qqe_smoothing, qqe_factor)
    second_rsi_ma, _ = _qqe_bands(closes, qqe2_rsi_length, qqe2_smoothing, qqe2_factor)
    centered_trend = [None if value is None else value - 50.0 for value in first_trend]
    basis = _rolling_sma(centered_trend, bollinger_length)
    deviations = _rolling_std(centered_trend, bollinger_length)
    required = (baseline[-1], range_average[-1], first_rsi_ma[-1], second_rsi_ma[-1], basis[-1], deviations[-1])
    if any(value is None for value in required):
        return None
    upper = float(basis[-1]) + bollinger_multiplier * float(deviations[-1])
    lower = float(basis[-1]) - bollinger_multiplier * float(deviations[-1])
    first_centered = float(first_rsi_ma[-1]) - 50.0
    second_centered = float(second_rsi_ma[-1]) - 50.0
    channel = ssl_channel_multiplier * float(range_average[-1])
    return SignalSnapshot(
        direction=directions[-1],
        previous_direction=directions[-2],
        ssl_upper=float(baseline[-1]) + channel,
        ssl_lower=float(baseline[-1]) - channel,
        qqe_long=second_centered > qqe2_threshold and first_centered > upper,
        qqe_short=second_centered < -qqe2_threshold and first_centered < lower,
    )


def _entry_filters(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    config: TriplePatternOscillationConfig,
) -> tuple[bool, bool]:
    """Return the long and short admission flags for the optional FMZ filters."""
    long_allowed = True
    short_allowed = True
    true_ranges = _true_ranges(highs, lows, closes)
    if config.atr_filter_enabled:
        atr_values = _rma([float(value) for value in true_ranges], int(config.atr_filter_length))
        atr_average = _rolling_sma(atr_values, int(config.atr_sma_length))[-1]
        atr_allowed = atr_values[-1] is not None and atr_average is not None and atr_values[-1] >= atr_average
        long_allowed = long_allowed and atr_allowed
        short_allowed = short_allowed and atr_allowed
    if config.ema_filter_enabled:
        ema_value = _ema([float(value) for value in closes], int(config.ema_filter_length))[-1]
        long_allowed = long_allowed and ema_value is not None and closes[-1] >= ema_value
        short_allowed = short_allowed and ema_value is not None and closes[-1] <= ema_value
    if config.adx_filter_enabled or config.dmi_filter_enabled:
        length = int(config.adx_length)
        smoothed_tr = 0.0
        smoothed_plus = 0.0
        smoothed_minus = 0.0
        dx_values: list[float | None] = []
        plus_value = 0.0
        minus_value = 0.0
        for index, true_range in enumerate(true_ranges):
            if index == 0:
                dx_values.append(None)
                continue
            up_move = highs[index] - highs[index - 1]
            down_move = lows[index - 1] - lows[index]
            dm_plus = max(up_move, 0.0) if up_move > down_move else 0.0
            dm_minus = max(down_move, 0.0) if down_move > up_move else 0.0
            smoothed_tr = smoothed_tr - smoothed_tr / length + true_range
            smoothed_plus = smoothed_plus - smoothed_plus / length + dm_plus
            smoothed_minus = smoothed_minus - smoothed_minus / length + dm_minus
            plus_value = smoothed_plus / smoothed_tr * 100.0 if smoothed_tr else 0.0
            minus_value = smoothed_minus / smoothed_tr * 100.0 if smoothed_tr else 0.0
            denominator = plus_value + minus_value
            dx_values.append(abs(plus_value - minus_value) / denominator * 100.0 if denominator else 0.0)
        adx_value = _rolling_sma(dx_values, length)[-1]
        if config.adx_filter_enabled:
            adx_allowed = adx_value is not None and adx_value > float(config.adx_threshold)
            long_allowed = long_allowed and adx_allowed
            short_allowed = short_allowed and adx_allowed
        if config.dmi_filter_enabled:
            long_allowed = long_allowed and plus_value >= minus_value
            short_allowed = short_allowed and plus_value <= minus_value
    return long_allowed, short_allowed


class TriplePatternOscillationConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_enabled: bool = True
    short_enabled: bool = True
    atr_filter_enabled: bool = False
    atr_filter_length: PositiveInt = 14
    atr_sma_length: PositiveInt = 40
    ema_filter_enabled: bool = False
    ema_filter_length: PositiveInt = 200
    adx_filter_enabled: bool = False
    dmi_filter_enabled: bool = False
    adx_length: PositiveInt = 20
    adx_threshold: PositiveFloat = 25.0
    supertrend_atr_length: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    ssl_length: PositiveInt = 30
    ssl_channel_multiplier: PositiveFloat = 0.2
    qqe_rsi_length: PositiveInt = 6
    qqe_smoothing: PositiveInt = 5
    qqe_factor: PositiveFloat = 3.0
    qqe_threshold: PositiveFloat = 3.0
    bollinger_length: PositiveInt = 50
    bollinger_multiplier: PositiveFloat = 0.35
    qqe2_rsi_length: PositiveInt = 6
    qqe2_smoothing: PositiveInt = 5
    qqe2_factor: PositiveFloat = 1.61
    qqe2_threshold: PositiveFloat = 3.0
    sl_tp_enabled: bool = True
    trailing_stop_enabled: bool = False
    stop_loss_type: str = "ATR"
    stop_atr_length: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 3.0
    stop_percent: PositiveFloat = 3.0
    stop_lookback: PositiveInt = 30
    take_profit_enabled: bool = True
    risk_reward_ratio: PositiveFloat = 1.8
    take_profit_quantity_percent: PositiveFloat = 50.0
    risk_management_enabled: bool = True
    risk_per_trade_percent: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30


class TriplePatternOscillation(Strategy):
    def __init__(self, config: TriplePatternOscillationConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=1000)
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._entry_quantity = None
        self._take_profit_executed = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        if self._has_pending():
            return
        highs = [item.high.as_double() for item in self._bars]
        lows = [item.low.as_double() for item in self._bars]
        closes = [item.close.as_double() for item in self._bars]
        long_position = self.portfolio.is_net_long(self.config.instrument_id)
        short_position = self.portfolio.is_net_short(self.config.instrument_id)
        if self._handle_protective_exit(bar, long_position, short_position):
            return
        snapshot = calculate_signal_snapshot(
            highs,
            lows,
            closes,
            supertrend_atr_length=int(self.config.supertrend_atr_length),
            supertrend_factor=float(self.config.supertrend_factor),
            ssl_length=int(self.config.ssl_length),
            ssl_channel_multiplier=float(self.config.ssl_channel_multiplier),
            qqe_rsi_length=int(self.config.qqe_rsi_length),
            qqe_smoothing=int(self.config.qqe_smoothing),
            qqe_factor=float(self.config.qqe_factor),
            bollinger_length=int(self.config.bollinger_length),
            bollinger_multiplier=float(self.config.bollinger_multiplier),
            qqe2_rsi_length=int(self.config.qqe2_rsi_length),
            qqe2_smoothing=int(self.config.qqe2_smoothing),
            qqe2_factor=float(self.config.qqe2_factor),
            qqe2_threshold=float(self.config.qqe2_threshold),
        )
        if snapshot is None:
            return
        long_allowed, short_allowed = _entry_filters(highs, lows, closes, self.config)
        long_signal = self.config.long_enabled and long_allowed and snapshot.long_flip and closes[-1] > snapshot.ssl_upper and snapshot.qqe_long
        short_signal = self.config.short_enabled and short_allowed and snapshot.short_flip and closes[-1] < snapshot.ssl_lower and snapshot.qqe_short
        if long_position and snapshot.short_flip:
            self._close_position()
            if short_signal:
                self._enter(OrderSide.SELL, closes[-1], highs, lows, closes)
            return
        if short_position and snapshot.long_flip:
            self._close_position()
            if long_signal:
                self._enter(OrderSide.BUY, closes[-1], highs, lows, closes)
            return
        if long_position or short_position:
            self._update_trailing_stop(bar, long_position)
            return
        if long_signal:
            self._enter(OrderSide.BUY, closes[-1], highs, lows, closes)
        elif short_signal:
            self._enter(OrderSide.SELL, closes[-1], highs, lows, closes)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_for_entry(
        self,
        side: OrderSide,
        price: float,
        highs: list[float],
        lows: list[float],
        closes: list[float],
    ) -> float:
        if self.config.stop_loss_type == "Percent":
            distance = price * float(self.config.stop_percent) / 100.0
            return price - distance if side == OrderSide.BUY else price + distance
        if self.config.stop_loss_type == "Previous LL / HH":
            lookback = int(self.config.stop_lookback)
            return min(lows[-lookback:]) if side == OrderSide.BUY else max(highs[-lookback:])
        atr = _rma([float(value) for value in _true_ranges(highs, lows, closes)], int(self.config.stop_atr_length))[-1]
        distance = float(atr or 0.0) * float(self.config.stop_atr_multiplier)
        return price - distance if side == OrderSide.BUY else price + distance

    def _enter(self, side: OrderSide, price: float, highs: list[float], lows: list[float], closes: list[float]) -> None:
        if self.instrument is None:
            return
        stop_price = self._stop_for_entry(side, price, highs, lows, closes)
        risk_fraction = abs(price - stop_price) / max(price, 1e-12)
        notional_fraction = float(self.config.risk_per_trade_percent) / 100.0 / max(risk_fraction, 1e-12) if self.config.risk_management_enabled else 1.0
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return
        raw_quantity = balance.as_double() * notional_fraction / (price * float(self.instrument.multiplier))
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        self._stop_price = stop_price if self.config.sl_tp_enabled else None
        risk_distance = abs(price - stop_price)
        self._take_profit_price = (
            price + risk_distance * float(self.config.risk_reward_ratio)
            if side == OrderSide.BUY
            else price - risk_distance * float(self.config.risk_reward_ratio)
        )
        self._entry_quantity = quantity
        self._take_profit_executed = False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _handle_protective_exit(self, bar: Bar, long_position: bool, short_position: bool) -> bool:
        if not self.config.sl_tp_enabled or self._stop_price is None:
            return False
        stop_hit = (long_position and bar.low.as_double() <= self._stop_price) or (short_position and bar.high.as_double() >= self._stop_price)
        if stop_hit:
            self._close_position()
            return True
        take_hit = self.config.take_profit_enabled and self._take_profit_price is not None and not self._take_profit_executed and (
            (long_position and bar.high.as_double() >= self._take_profit_price)
            or (short_position and bar.low.as_double() <= self._take_profit_price)
        )
        if take_hit and self.instrument is not None and self._entry_quantity is not None:
            raw = self._entry_quantity.as_double() * float(self.config.take_profit_quantity_percent) / 100.0
            try:
                quantity = self.instrument.make_qty(raw, round_down=True)
            except ValueError:
                return False
            side = OrderSide.SELL if long_position else OrderSide.BUY
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                    reduce_only=True,
                ),
            )
            self._take_profit_executed = True
            return True
        return False

    def _update_trailing_stop(self, bar: Bar, long_position: bool) -> None:
        if not self.config.trailing_stop_enabled or self._stop_price is None:
            return
        highs = [item.high.as_double() for item in self._bars]
        lows = [item.low.as_double() for item in self._bars]
        closes = [item.close.as_double() for item in self._bars]
        source = bar.high.as_double() if long_position else bar.low.as_double()
        candidate = self._stop_for_entry(OrderSide.BUY if long_position else OrderSide.SELL, source, highs, lows, closes)
        self._stop_price = max(self._stop_price, candidate) if long_position else min(self._stop_price, candidate)

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_trade_state()

    def _reset_trade_state(self) -> None:
        self._stop_price = None
        self._take_profit_price = None
        self._entry_quantity = None
        self._take_profit_executed = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._reset_trade_state()
