from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from statistics import pstdev

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(previous: float | None, value: float, period: int) -> float:
    """Return one Pine-compatible recursive EMA step."""
    if period < 1:
        raise ValueError("period must be at least one")
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def rma_next(previous: float | None, value: float, period: int) -> float:
    """Return one Wilder moving-average step after an external seed."""
    if period < 1:
        raise ValueError("period must be at least one")
    if previous is None:
        return value
    return (value + (period - 1.0) * previous) / period


def weighted_average(values: deque[float], period: int) -> float | None:
    """Return a linearly weighted average of the latest period values."""
    if len(values) < period:
        return None
    tail = list(values)[-period:]
    denominator = period * (period + 1) / 2.0
    return sum((index + 1) * value for index, value in enumerate(tail)) / denominator


def entry_direction(
    *,
    qqe_buy: bool,
    qqe_sell: bool,
    ssl_buy: bool,
    ssl_sell: bool,
    wae_buy: bool,
    wae_sell: bool,
) -> OrderSide | None:
    """Return the FMZ entry side when all three directional gates agree."""
    if qqe_buy and ssl_buy and wae_buy:
        return OrderSide.BUY
    if qqe_sell and ssl_sell and wae_sell:
        return OrderSide.SELL
    return None


def risk_quantity(
    *,
    equity: float,
    risk_percent: float,
    entry_price: float,
    stop_price: float,
    multiplier: float,
) -> float | None:
    """Return base quantity risking the configured equity percentage at the stop."""
    distance = abs(entry_price - stop_price)
    if equity <= 0.0 or risk_percent <= 0.0 or distance <= 0.0 or multiplier <= 0.0:
        return None
    return equity * risk_percent / 100.0 / (distance * multiplier)


def should_exit(
    *,
    is_long: bool,
    high: float,
    low: float,
    close: float,
    entry_price: float,
    stop_price: float,
    ssl_exit_up: bool,
    ssl_exit_down: bool,
) -> bool:
    """Apply the fixed swing stop and profitable-only SSL exit behavior."""
    if is_long:
        return low <= stop_price or (ssl_exit_down and close > entry_price)
    return high >= stop_price or (ssl_exit_up and close < entry_price)


class _RsiState:
    """Incremental Wilder RSI state matching a completed-bar source."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: deque[float] = deque(maxlen=period)
        self.seed_losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return None
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            self.average_gain = rma_next(self.average_gain, gain, self.period)
            self.average_loss = rma_next(self.average_loss, loss, self.period)
        if self.average_loss == 0.0:
            return 100.0
        ratio = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + ratio)


class _QqePrimary:
    """Incremental primary QQE line and Bollinger color state."""

    def __init__(self, rsi_period: int, smoothing: int, factor: float, bb_length: int, bb_mult: float) -> None:
        self.rsi = _RsiState(rsi_period)
        self.smoothing = smoothing
        self.wilders_period = rsi_period * 2 - 1
        self.factor = factor
        self.bb_length = bb_length
        self.bb_mult = bb_mult
        self.rsi_ma: float | None = None
        self.previous_rsi_ma: float | None = None
        self.ma_atr: float | None = None
        self.dar_ema: float | None = None
        self.long_band: float | None = None
        self.short_band: float | None = None
        self.previous_long_band: float | None = None
        self.previous_short_band: float | None = None
        self.trend = 1
        self.fast_history: deque[float] = deque(maxlen=bb_length)

    def update(self, close: float) -> tuple[float, float, float] | None:
        rsi = self.rsi.update(close)
        if rsi is None:
            return None
        new_rsi_ma = ema_next(self.rsi_ma, rsi, self.smoothing)
        if self.rsi_ma is None:
            self.rsi_ma = new_rsi_ma
            self.previous_rsi_ma = new_rsi_ma
            return None
        atr_rsi = abs(new_rsi_ma - self.rsi_ma)
        self.previous_rsi_ma = self.rsi_ma
        self.rsi_ma = new_rsi_ma
        self.ma_atr = ema_next(self.ma_atr, atr_rsi, self.wilders_period)
        self.dar_ema = ema_next(self.dar_ema, self.ma_atr, self.wilders_period)
        dar = self.dar_ema * self.factor
        new_long = new_rsi_ma - dar
        new_short = new_rsi_ma + dar
        prior_long = self.long_band
        prior_short = self.short_band
        if prior_long is not None and self.previous_rsi_ma > prior_long and new_rsi_ma > prior_long:
            self.long_band = max(prior_long, new_long)
        else:
            self.long_band = new_long
        if prior_short is not None and self.previous_rsi_ma < prior_short and new_rsi_ma < prior_short:
            self.short_band = min(prior_short, new_short)
        else:
            self.short_band = new_short
        if prior_short is not None and self.previous_short_band is not None:
            if self.previous_rsi_ma <= self.previous_short_band and new_rsi_ma > prior_short:
                self.trend = 1
        if prior_long is not None and self.previous_long_band is not None:
            if self.previous_long_band <= self.previous_rsi_ma and prior_long > new_rsi_ma:
                self.trend = -1
        self.previous_long_band = prior_long
        self.previous_short_band = prior_short
        fast = self.long_band if self.trend == 1 else self.short_band
        self.fast_history.append(fast - 50.0)
        if len(self.fast_history) < self.bb_length:
            return None
        basis = sum(self.fast_history) / self.bb_length
        deviation = pstdev(self.fast_history) * self.bb_mult
        return new_rsi_ma, basis + deviation, basis - deviation


class _HmaState:
    """Incremental Hull moving average for a single price series."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.half_period = max(1, period // 2)
        self.root_period = max(1, round(sqrt(period)))
        self.source: deque[float] = deque(maxlen=period)
        self.intermediate: deque[float] = deque(maxlen=self.root_period)

    def update(self, value: float) -> float | None:
        self.source.append(value)
        half = weighted_average(self.source, self.half_period)
        full = weighted_average(self.source, self.period)
        if half is None or full is None:
            return None
        self.intermediate.append(2.0 * half - full)
        return weighted_average(self.intermediate, self.root_period)


class QqeModSslHybridWaddahAttarExplosionConfig(StrategyConfig, frozen=True):
    """Configuration preserving the active numeric FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    swing_length: PositiveInt = 10
    account_risk_percent: PositiveFloat = 2.0
    qqe_rsi_length: PositiveInt = 6
    qqe_rsi_smoothing: PositiveInt = 6
    qqe_factor: PositiveFloat = 3.0
    qqe_threshold: PositiveFloat = 3.0
    qqe_bb_length: PositiveInt = 50
    qqe_bb_multiplier: PositiveFloat = 0.35
    qqe2_rsi_length: PositiveInt = 6
    qqe2_rsi_smoothing: PositiveInt = 5
    qqe2_factor: PositiveFloat = 1.61
    qqe2_threshold: PositiveFloat = 3.0
    baseline_length: PositiveInt = 60
    exit_length: PositiveInt = 15
    base_channel_multiplier: PositiveFloat = 0.2
    wae_sensitivity: PositiveInt = 180
    wae_fast_length: PositiveInt = 20
    wae_slow_length: PositiveInt = 40
    wae_channel_length: PositiveInt = 20
    wae_bb_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30


class QqeModSslHybridWaddahAttarExplosion(Strategy):
    """Bar-based port of the FMZ QQE, SSL Hybrid, and WAE strategy."""

    def __init__(self, config: QqeModSslHybridWaddahAttarExplosionConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._qqe = _QqePrimary(
            config.qqe_rsi_length,
            config.qqe_rsi_smoothing,
            float(config.qqe_factor),
            config.qqe_bb_length,
            float(config.qqe_bb_multiplier),
        )
        self._qqe2 = _RsiState(config.qqe2_rsi_length)
        self._qqe2_ma: float | None = None
        self._baseline = _HmaState(config.baseline_length)
        self._exit_high = _HmaState(config.exit_length)
        self._exit_low = _HmaState(config.exit_length)
        self._range_ema: float | None = None
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._previous_macd: float | None = None
        self._wae_closes: deque[float] = deque(maxlen=config.wae_channel_length)
        self._lows: deque[float] = deque(maxlen=config.swing_length)
        self._highs: deque[float] = deque(maxlen=config.swing_length)
        self._previous_close: float | None = None
        self._previous_qqe_green = False
        self._previous_qqe_red = False
        self._exit_hlv = 0
        self._previous_ssl_exit: float | None = None
        self._stop_price = 0.0
        self._entry_price = 0.0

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
            self._process_bar(data, allow_trading=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_trading=True)

    def _process_bar(self, bar: Bar, *, allow_trading: bool) -> None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_close = self._previous_close
        true_range = high - low
        if prior_close is not None:
            true_range = max(true_range, abs(high - prior_close), abs(low - prior_close))
        self._previous_close = close

        self._lows.append(low)
        self._highs.append(high)
        qqe_primary = self._qqe.update(close)
        qqe2 = self._qqe2.update(close)
        if qqe2 is not None:
            self._qqe2_ma = ema_next(self._qqe2_ma, qqe2, self.config.qqe2_rsi_smoothing)
        baseline = self._baseline.update(close)
        self._range_ema = ema_next(self._range_ema, true_range, self.config.baseline_length)
        exit_high = self._exit_high.update(high)
        exit_low = self._exit_low.update(low)

        self._fast_ema = ema_next(self._fast_ema, close, self.config.wae_fast_length)
        self._slow_ema = ema_next(self._slow_ema, close, self.config.wae_slow_length)
        macd = self._fast_ema - self._slow_ema
        t1 = 0.0 if self._previous_macd is None else (
            macd - self._previous_macd
        ) * self.config.wae_sensitivity
        self._previous_macd = macd
        self._wae_closes.append(close)

        ssl_exit_up = False
        ssl_exit_down = False
        ssl_exit: float | None = None
        if exit_high is not None and exit_low is not None:
            if close > exit_high:
                self._exit_hlv = 1
            elif close < exit_low:
                self._exit_hlv = -1
            ssl_exit = exit_high if self._exit_hlv < 0 else exit_low
            if self._previous_ssl_exit is not None and prior_close is not None:
                ssl_exit_up = prior_close <= self._previous_ssl_exit and close > ssl_exit
                ssl_exit_down = self._previous_ssl_exit <= prior_close and ssl_exit > close
            self._previous_ssl_exit = ssl_exit

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if allow_trading and (is_long or is_short):
            entry = self._average_entry_price() or self._entry_price
            if should_exit(
                is_long=is_long,
                high=high,
                low=low,
                close=close,
                entry_price=entry,
                stop_price=self._stop_price,
                ssl_exit_up=ssl_exit_up,
                ssl_exit_down=ssl_exit_down,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
                self._stop_price = 0.0
            return

        if qqe_primary is None or self._qqe2_ma is None or baseline is None:
            return
        if len(self._wae_closes) < self.config.wae_channel_length:
            return
        rsi_ma, upper, lower = qqe_primary
        qqe_green = self._qqe2_ma - 50.0 > self.config.qqe2_threshold and rsi_ma - 50.0 > upper
        qqe_red = self._qqe2_ma - 50.0 < -self.config.qqe2_threshold and rsi_ma - 50.0 < lower
        qqe_buy = qqe_green and not self._previous_qqe_green
        qqe_sell = qqe_red and not self._previous_qqe_red
        self._previous_qqe_green = qqe_green
        self._previous_qqe_red = qqe_red

        channel = self._range_ema * float(self.config.base_channel_multiplier)
        ssl_buy = close > baseline + channel and close > baseline
        ssl_sell = close < baseline - channel and close < baseline
        explosion = pstdev(self._wae_closes) * 2.0 * float(self.config.wae_bb_multiplier)
        wae_buy = t1 > 0.0 and t1 > explosion
        wae_sell = t1 < 0.0 and -t1 > explosion
        side = entry_direction(
            qqe_buy=qqe_buy,
            qqe_sell=qqe_sell,
            ssl_buy=ssl_buy,
            ssl_sell=ssl_sell,
            wae_buy=wae_buy,
            wae_sell=wae_sell,
        )
        if not allow_trading or side is None or self._has_pending_orders() or is_long or is_short:
            return
        stop = min(self._lows) if side == OrderSide.BUY else max(self._highs)
        self._enter(side, close, stop)

    def _enter(self, side: OrderSide, close: float, stop: float) -> None:
        quantity = self._position_quantity(close, stop)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_price = close
        self._stop_price = stop
        self.submit_order(order)

    def _position_quantity(self, close: float, stop: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
            return None
        raw = risk_quantity(
            equity=balance.as_double(),
            risk_percent=float(self.config.account_risk_percent),
            entry_price=close,
            stop_price=stop,
            multiplier=float(self.instrument.multiplier),
        )
        if raw is None:
            self.log.warning("Skipped entry because the swing stop has zero distance")
            return None
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity below instrument minimum: {raw}")
            return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
