from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class VwapRsiDynamicBollingerConfig(StrategyConfig, frozen=True):
    """Configuration for the bar-based FMZ migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 16
    bb_length: PositiveInt = 14
    bb_std: PositiveFloat = 2.0
    backcandles: PositiveInt = 15
    atr_length: PositiveInt = 7
    atr_multiplier: PositiveFloat = 1.2
    tp_sl_ratio: PositiveFloat = 1.5
    long_rsi_threshold: float = 45.0
    short_rsi_threshold: float = 55.0
    long_exit_rsi: float = 90.0
    short_exit_rsi: float = 10.0
    trade_size: PositiveFloat = 0.001
    warmup_days: PositiveInt = 1


class _PineRma:
    """Pine-compatible RMA with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = (self.value * (self.period - 1) + value) / self.period

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineRsi:
    """RSI state using Pine's RMA gain and loss smoothing."""

    def __init__(self, period: int) -> None:
        self._gains = _PineRma(period)
        self._losses = _PineRma(period)
        self._previous: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> None:
        if self._previous is None:
            self._previous = close
            return
        change = close - self._previous
        self._previous = close
        self._gains.update(max(change, 0.0))
        self._losses.update(max(-change, 0.0))
        if self._gains.value is None or self._losses.value is None:
            return
        if self._losses.value == 0.0:
            self.value = 100.0
        elif self._gains.value == 0.0:
            self.value = 0.0
        else:
            ratio = self._gains.value / self._losses.value
            self.value = 100.0 - 100.0 / (1.0 + ratio)

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._previous = None
        self.value = None


class _PineAtr:
    """ATR state using true range and Pine's RMA smoothing."""

    def __init__(self, period: int) -> None:
        self._ranges = _PineRma(period)
        self._previous_close: float | None = None

    @property
    def value(self) -> float | None:
        return self._ranges.value

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._ranges.update(true_range)
        self._previous_close = close

    def reset(self) -> None:
        self._ranges.reset()
        self._previous_close = None


class _SessionVwap:
    """Close-based VWAP reset at each UTC session boundary."""

    _NANOSECONDS_PER_DAY = 86_400_000_000_000

    def __init__(self) -> None:
        self._session: int | None = None
        self._price_volume = 0.0
        self._volume = 0.0
        self.value: float | None = None

    def update(self, close: float, volume: float, ts_event: int) -> None:
        session = ts_event // self._NANOSECONDS_PER_DAY
        if session != self._session:
            self._session = session
            self._price_volume = 0.0
            self._volume = 0.0
        self._price_volume += close * volume
        self._volume += volume
        self.value = self._price_volume / self._volume if self._volume > 0.0 else None

    def reset(self) -> None:
        self._session = None
        self._price_volume = 0.0
        self._volume = 0.0
        self.value = None


class VwapRsiDynamicBollinger(Strategy):
    """VWAP trend and Bollinger rejection strategy with ATR risk exits."""

    def __init__(self, config: VwapRsiDynamicBollingerConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._rsi = _PineRsi(config.rsi_length)
        self._atr = _PineAtr(config.atr_length)
        self._vwap = _SessionVwap()
        self._closes: deque[float] = deque(maxlen=max(config.bb_length, config.backcandles))
        self._vwap_closes: deque[float] = deque(maxlen=config.backcandles)
        self._vwaps: deque[float] = deque(maxlen=config.backcandles)
        self._pending_stop: float | None = None
        self._pending_target: float | None = None
        self._active_stop: float | None = None
        self._active_target: float | None = None
        self._was_position_open = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        self._sync_position_state(is_long or is_short)

        if is_long or is_short:
            if self._exit_reason(
                is_long=is_long,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                rsi=self._rsi.value,
            ) is not None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if not self._indicators_ready():
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if signal is not None and self._atr.value is not None:
            self._enter(signal, bar.close.as_double(), self._atr.value)

    def _update_indicators(self, bar: Bar) -> OrderSide | None:
        """Update all bar states and return the current signal direction."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._rsi.update(close)
        self._atr.update(high, low, close)
        self._vwap.update(close, volume, bar.ts_event)
        if self._vwap.value is not None:
            self._vwap_closes.append(close)
            self._vwaps.append(self._vwap.value)

        bands = self._bollinger_values(tuple(self._closes), self.config.bb_length, self.config.bb_std)
        vwap_signal = self._vwap_signal(
            tuple(self._vwap_closes),
            tuple(self._vwaps),
            self.config.backcandles,
        )
        if bands is None or self._rsi.value is None:
            return None
        _, upper, lower = bands
        return self._entry_side(
            close=close,
            lower=lower,
            upper=upper,
            rsi=self._rsi.value,
            vwap_signal=vwap_signal,
            long_rsi_threshold=self.config.long_rsi_threshold,
            short_rsi_threshold=self.config.short_rsi_threshold,
        )

    @staticmethod
    def _bollinger_values(
        closes: tuple[float, ...],
        length: int,
        std_multiplier: float,
    ) -> tuple[float, float, float] | None:
        """Return middle, upper, and lower bands using population deviation."""
        if len(closes) < length:
            return None
        window = closes[-length:]
        middle = sum(window) / length
        deviation = sqrt(sum((value - middle) ** 2 for value in window) / length)
        return middle, middle + std_multiplier * deviation, middle - std_multiplier * deviation

    @staticmethod
    def _vwap_signal(closes: tuple[float, ...], vwaps: tuple[float, ...], lookback: int) -> int:
        """Return 2 above, 1 below, or 0 mixed for the complete lookback."""
        if len(closes) < lookback or len(vwaps) < lookback:
            return 0
        pairs = tuple(zip(closes[-lookback:], vwaps[-lookback:]))
        all_above = all(close >= vwap for close, vwap in pairs)
        all_below = all(close <= vwap for close, vwap in pairs)
        if all_above and all_below:
            return 3
        if all_above:
            return 2
        if all_below:
            return 1
        return 0

    @staticmethod
    def _entry_side(
        *,
        close: float,
        lower: float,
        upper: float,
        rsi: float,
        vwap_signal: int,
        long_rsi_threshold: float,
        short_rsi_threshold: float,
    ) -> OrderSide | None:
        """Return the source signal direction without adding extra filters."""
        if vwap_signal == 2 and close <= lower and rsi < long_rsi_threshold:
            return OrderSide.BUY
        if vwap_signal == 1 and close >= upper and rsi > short_rsi_threshold:
            return OrderSide.SELL
        return None

    @staticmethod
    def _risk_prices(
        side: OrderSide,
        close: float,
        atr: float,
        atr_multiplier: float,
        tp_sl_ratio: float,
    ) -> tuple[float, float]:
        """Return stop and target prices derived from the signal bar close."""
        distance = atr * atr_multiplier
        if side == OrderSide.BUY:
            return close - distance, close + distance * tp_sl_ratio
        return close + distance, close - distance * tp_sl_ratio

    def _enter(self, side: OrderSide, close: float, atr: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.trade_size)
        except ValueError:
            self.log.warning(f"Configured trade size is invalid for the instrument: {self.config.trade_size}")
            return
        self._pending_stop, self._pending_target = self._risk_prices(
            side,
            close,
            atr,
            self.config.atr_multiplier,
            self.config.tp_sl_ratio,
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _sync_position_state(self, is_open: bool) -> None:
        if is_open and not self._was_position_open:
            self._active_stop = self._pending_stop
            self._active_target = self._pending_target
            self._pending_stop = None
            self._pending_target = None
        elif not is_open and self._was_position_open:
            self._active_stop = None
            self._active_target = None
        self._was_position_open = is_open

    def _exit_reason(self, *, is_long: bool, high: float, low: float, rsi: float | None) -> str | None:
        """Return the first active exit reason, checking the stop conservatively."""
        if self._active_stop is not None:
            if (is_long and low <= self._active_stop) or (not is_long and high >= self._active_stop):
                return "stop_loss"
        if self._active_target is not None:
            if (is_long and high >= self._active_target) or (not is_long and low <= self._active_target):
                return "take_profit"
        if rsi is not None:
            if is_long and rsi >= self.config.long_exit_rsi:
                return "rsi_exit"
            if not is_long and rsi <= self.config.short_exit_rsi:
                return "rsi_exit"
        return None

    def _indicators_ready(self) -> bool:
        return (
            self._rsi.value is not None
            and self._atr.value is not None
            and len(self._closes) >= self.config.bb_length
            and len(self._vwaps) >= self.config.backcandles
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._atr.reset()
        self._vwap.reset()
        self._closes.clear()
        self._vwap_closes.clear()
        self._vwaps.clear()
        self._pending_stop = None
        self._pending_target = None
        self._active_stop = None
        self._active_target = None
        self._was_position_open = False
