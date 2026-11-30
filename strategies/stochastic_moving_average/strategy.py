from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        self.value = sum(self._values) / self.period
        return self.value


class _Ema:
    """Recursive EMA initialized from the first available source value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class _SeededRma:
    """Wilder average initialized with an SMA for ATR calculation."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


def _stochastic_zone(
    values: list[float],
    threshold: float,
    *,
    below: bool,
    all_required: bool,
) -> bool:
    """Return the FMZ lookback-zone result for values ordered newest first.

    The source loop overwrites the result for each bar when ``all_required`` is
    enabled, so the oldest selected value determines that optional mode.
    """

    result = False
    for value in values:
        matches = value < threshold if below else value > threshold
        if matches:
            result = True
        elif all_required:
            result = False
    return result


def _entry_signals(
    *,
    current_k: float,
    previous_k: float,
    current_d: float,
    previous_d: float,
    stochastic_values: list[float],
    oversold: float,
    overbought: float,
    all_required: bool,
    fast_ema: float,
    slow_ema: float,
    close: float,
    activate_longs: bool,
    activate_shorts: bool,
) -> tuple[bool, bool]:
    """Return ``(long_entry, short_entry)`` for one completed source bar."""

    bull_cross = current_k > current_d and previous_k <= previous_d
    bear_cross = current_d > current_k and previous_d <= previous_k
    oversold_zone = _stochastic_zone(
        stochastic_values,
        oversold,
        below=True,
        all_required=all_required,
    )
    overbought_zone = _stochastic_zone(
        stochastic_values,
        overbought,
        below=False,
        all_required=all_required,
    )
    long_entry = (
        activate_longs
        and bull_cross
        and oversold_zone
        and fast_ema > slow_ema
        and close < fast_ema
        and close >= slow_ema
    )
    short_entry = (
        activate_shorts
        and bear_cross
        and overbought_zone
        and fast_ema < slow_ema
        and close > fast_ema
        and close <= slow_ema
    )
    return long_entry, short_entry


class StochasticMovingAverageConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    activate_longs: bool = True
    activate_shorts: bool = True
    risk_reward: float = 1.0
    risk_equity_enabled: bool = False
    risk_percent_equity: float = 1.0
    risk_usd_enabled: bool = False
    risk_usd: float = 1000.0
    fixed_notional: float = 100.0
    atr_multiplier: float = 1.0
    atr_length: int = 14
    stochastic_k_length: int = 14
    stochastic_d_length: int = 3
    stochastic_overbought: float = 80.0
    stochastic_oversold: float = 20.0
    stochastic_lookback: int = 0
    stochastic_all_required: bool = False
    fast_ema_length: int = 21
    slow_ema_length: int = 50
    warmup_days: int = 3


class StochasticMovingAverage(Strategy):
    """EMA retracement entries confirmed by stochastic crosses and ATR exits.

    FMZ strategy 435848 uses completed one-hour bars. A signal submits a market
    order for the next available fill. Stop and target prices are frozen from
    the signal close and remain active until the position exits.
    """

    def __init__(self, config: StochasticMovingAverageConfig) -> None:
        super().__init__(config)
        self._validate_config(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = int(config.stochastic_k_length) + int(config.stochastic_lookback) + 2
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._k_values: deque[float] = deque(maxlen=int(config.stochastic_lookback) + 2)
        self._d_sma = _RollingSma(int(config.stochastic_d_length))
        self._fast_ema = _Ema(int(config.fast_ema_length))
        self._slow_ema = _Ema(int(config.slow_ema_length))
        self._atr = _SeededRma(int(config.atr_length))
        self._previous_close: float | None = None
        self._previous_k: float | None = None
        self._previous_d: float | None = None
        self._last_atr: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    @staticmethod
    def _validate_config(config: StochasticMovingAverageConfig) -> None:
        positive_fields = {
            "risk_reward": config.risk_reward,
            "risk_percent_equity": config.risk_percent_equity,
            "risk_usd": config.risk_usd,
            "fixed_notional": config.fixed_notional,
            "atr_multiplier": config.atr_multiplier,
            "atr_length": config.atr_length,
            "stochastic_k_length": config.stochastic_k_length,
            "stochastic_d_length": config.stochastic_d_length,
            "fast_ema_length": config.fast_ema_length,
            "slow_ema_length": config.slow_ema_length,
            "warmup_days": config.warmup_days,
        }
        for name, value in positive_fields.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if config.stochastic_lookback < 0:
            raise ValueError("stochastic_lookback must be non-negative")
        if not 0 <= config.stochastic_oversold <= 100:
            raise ValueError("stochastic_oversold must be between 0 and 100")
        if not 0 <= config.stochastic_overbought <= 100:
            raise ValueError("stochastic_overbought must be between 0 and 100")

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
        had_long = self.portfolio.is_net_long(self.config.instrument_id)
        had_short = self.portfolio.is_net_short(self.config.instrument_id)
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        if had_long or had_short:
            if self._brackets_hit(bar.high.as_double(), bar.low.as_double(), had_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            return

        long_entry, short_entry = signals
        close = bar.close.as_double()
        atr = self._last_atr
        if atr is None:
            return
        distance = atr * float(self.config.atr_multiplier)
        if long_entry:
            self._set_brackets(
                close - distance,
                close + distance * float(self.config.risk_reward),
            )
            self._enter(OrderSide.BUY, close, distance)
        elif short_entry:
            self._set_brackets(
                close + distance,
                close - distance * float(self.config.risk_reward),
            )
            self._enter(OrderSide.SELL, close, distance)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        fast_ema = self._fast_ema.update(close)
        slow_ema = self._slow_ema.update(close)
        current_k = self._raw_stochastic_k()
        current_d = None if current_k is None else self._d_sma.update(current_k)
        if current_k is not None:
            self._k_values.append(current_k)

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        self._last_atr = self._atr.update(true_range)

        ready = (
            fast_ema is not None
            and slow_ema is not None
            and current_k is not None
            and current_d is not None
            and self._previous_k is not None
            and self._previous_d is not None
            and self._last_atr is not None
            and len(self._k_values) >= int(self.config.stochastic_lookback) + 1
        )
        if not ready:
            if current_k is not None:
                self._previous_k = current_k
            if current_d is not None:
                self._previous_d = current_d
            return None

        signals = _entry_signals(
            current_k=current_k,
            previous_k=self._previous_k,
            current_d=current_d,
            previous_d=self._previous_d,
            stochastic_values=list(reversed(self._k_values))[
                : int(self.config.stochastic_lookback) + 1
            ],
            oversold=float(self.config.stochastic_oversold),
            overbought=float(self.config.stochastic_overbought),
            all_required=bool(self.config.stochastic_all_required),
            fast_ema=fast_ema,
            slow_ema=slow_ema,
            close=close,
            activate_longs=bool(self.config.activate_longs),
            activate_shorts=bool(self.config.activate_shorts),
        )
        self._previous_k = current_k
        self._previous_d = current_d
        return signals if trade else None

    def _raw_stochastic_k(self) -> float | None:
        length = int(self.config.stochastic_k_length)
        if len(self._closes) < length:
            return None
        highest = max(list(self._highs)[-length:])
        lowest = min(list(self._lows)[-length:])
        if highest == lowest:
            return 0.0
        return 100.0 * (self._closes[-1] - lowest) / (highest - lowest)

    def _set_brackets(self, stop: float, take_profit: float) -> None:
        self._stop_price = stop
        self._take_profit_price = take_profit

    def _brackets_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop_distance: float) -> None:
        quantity = self._quantity(price, stop_distance)
        if quantity is None:
            self._clear_brackets()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float, stop_distance: float):
        assert self.instrument is not None
        if self.config.risk_equity_enabled:
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            balance = account.balance_total(self.instrument.settlement_currency) if account else None
            if balance is None:
                return None
            raw = balance.as_double() * float(self.config.risk_percent_equity) / 100.0 / stop_distance
        elif self.config.risk_usd_enabled:
            raw = float(self.config.risk_usd) / stop_distance
        else:
            raw = float(self.config.fixed_notional) / (
                price * float(self.instrument.multiplier)
            )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
