from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    """Calculate a Pine-style EMA seeded by a simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Add one value and return the current EMA when initialized."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value += self.alpha * (value - self.value)
        return self.value

    def reset(self) -> None:
        """Reset all accumulated EMA state."""
        self.seed.clear()
        self.value = None


@dataclass(frozen=True)
class SignalFlags:
    """Boolean indicator states used by the original entry conjunctions."""

    adx_up: bool
    adx_down: bool
    volume: bool
    sar_up: bool
    sar_down: bool
    rsi_long: bool
    rsi_short: bool
    macd_up: bool
    macd_down: bool
    delta_up: bool
    delta_down: bool
    ma_up: bool
    ma_down: bool
    ma_speed_up: bool
    ma_speed_down: bool
    twap_up: bool
    jma_up: bool
    jma_down: bool
    range_up: bool
    range_down: bool
    momentum_up: bool
    momentum_down: bool


@dataclass(frozen=True)
class SourceBar:
    """Numeric OHLCV values for one completed source-timeframe bar."""

    open: float
    high: float
    low: float
    close: float
    volume: float


def signal_direction(flags: SignalFlags) -> str | None:
    """Return the source strategy direction when every filter agrees."""
    if all(
        (
            flags.adx_up,
            flags.volume,
            flags.sar_up,
            flags.rsi_long,
            flags.macd_up,
            flags.delta_up,
            flags.ma_up,
            flags.ma_speed_up,
            flags.twap_up,
            flags.jma_up,
            flags.range_up,
            flags.momentum_up,
        )
    ):
        return "LONG"
    if all(
        (
            flags.adx_down,
            flags.volume,
            flags.sar_down,
            flags.rsi_short,
            flags.macd_down,
            flags.delta_down,
            flags.ma_down,
            flags.ma_speed_down,
            flags.jma_down,
            flags.range_down,
            flags.momentum_down,
        )
    ):
        return "SHORT"
    return None


class SourceIndicators:
    """Maintain the numeric indicators used by FMZ strategy 365126."""

    def __init__(self, config: BtcUsdtPerpBotConfig) -> None:
        self.config = config
        history = max(
            config.volume_length,
            config.rsi_length + 1,
            config.ma_speed_length + 1,
            config.momentum_length + 1,
            config.range_length,
            config.delta_length,
        ) + 8
        self.opens: deque[float] = deque(maxlen=history)
        self.highs: deque[float] = deque(maxlen=history)
        self.lows: deque[float] = deque(maxlen=history)
        self.closes: deque[float] = deque(maxlen=history)
        self.sources: deque[float] = deque(maxlen=history)
        self.volumes: deque[float] = deque(maxlen=history)
        self.dx_values: deque[float] = deque(maxlen=config.adx_length)
        self.cvd_values: deque[float] = deque(maxlen=config.delta_length)
        self.macd_values: deque[float] = deque(maxlen=config.macd_signal_length)
        self.fast_ema = PineEma(config.macd_fast_length)
        self.slow_ema = PineEma(config.macd_slow_length)
        self.momentum_ema = PineEma(config.momentum_calc_length)
        self.momentum_main = PineEma(config.momentum_smooth_length)
        self.momentum_signal = PineEma(config.momentum_smooth_length)
        self.smoothed_tr = 0.0
        self.smoothed_plus = 0.0
        self.smoothed_minus = 0.0
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self.rsi_gains: deque[float] = deque(maxlen=config.rsi_length)
        self.rsi_losses: deque[float] = deque(maxlen=config.rsi_length)
        self.cvd = 0.0
        self.range_cma: float | None = None
        self.range_cts: float | None = None
        self.previous_vwma: float | None = None
        self.psar: float | None = None
        self.psar_up = True
        self.psar_ep: float | None = None
        self.psar_af = float(config.sar_start)

    @staticmethod
    def _sma(values: deque[float], period: int) -> float | None:
        """Return a simple moving average for a complete trailing window."""
        if len(values) < period:
            return None
        window = list(values)[-period:]
        return sum(window) / period

    def _update_adx(self, high: float, low: float, previous_high: float | None, previous_low: float | None, previous_close: float | None) -> tuple[bool, bool]:
        """Update the source's default Masanakamura ADX variant."""
        if previous_close is None or previous_high is None or previous_low is None:
            true_range = high - low
            plus_dm = minus_dm = 0.0
        else:
            true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
            plus_move = high - previous_high
            minus_move = previous_low - low
            plus_dm = max(plus_move, 0.0) if plus_move > minus_move else 0.0
            minus_dm = max(minus_move, 0.0) if minus_move > plus_move else 0.0
        period = self.config.adx_length
        self.smoothed_tr = self.smoothed_tr - self.smoothed_tr / period + true_range
        self.smoothed_plus = self.smoothed_plus - self.smoothed_plus / period + plus_dm
        self.smoothed_minus = self.smoothed_minus - self.smoothed_minus / period + minus_dm
        if self.smoothed_tr <= 0.0:
            return False, False
        plus = 100.0 * self.smoothed_plus / self.smoothed_tr
        minus = 100.0 * self.smoothed_minus / self.smoothed_tr
        if plus + minus > 0.0:
            self.dx_values.append(100.0 * abs(plus - minus) / (plus + minus))
        adx = self._sma(self.dx_values, period)
        if adx is None:
            return False, False
        return plus > minus and adx > self.config.adx_threshold, plus < minus and adx > self.config.adx_threshold

    def _update_rsi(self, close: float, previous_close: float | None) -> float | None:
        """Update the Wilder-smoothed RSI used by the Pine source."""
        if previous_close is None:
            return None
        change = close - previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        period = self.config.rsi_length
        if self.avg_gain is None or self.avg_loss is None:
            self.rsi_gains.append(gain)
            self.rsi_losses.append(loss)
            if len(self.rsi_gains) < period:
                return None
            self.avg_gain = sum(self.rsi_gains) / period
            self.avg_loss = sum(self.rsi_losses) / period
        else:
            self.avg_gain = (self.avg_gain * (period - 1) + gain) / period
            self.avg_loss = (self.avg_loss * (period - 1) + loss) / period
        if self.avg_loss == 0.0:
            return 100.0
        if self.avg_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self.avg_gain / self.avg_loss)

    def _update_range(self, source: float) -> tuple[bool, bool]:
        """Update the recursive range filter from the source code."""
        period = self.config.range_length
        sma = self._sma(self.sources, period)
        if sma is None:
            return False, False
        window = list(self.sources)[-period:]
        mean = sum(window) / period
        variance = sum((item - mean) ** 2 for item in window) / period
        variance *= self.config.range_multiplier
        previous_cma = source if self.range_cma is None else self.range_cma
        previous_cts = source if self.range_cts is None else self.range_cts
        secma = (sma - previous_cma) ** 2
        sects = (source - previous_cts) ** 2
        ka = 1.0 - variance / secma if secma > variance and secma > 0.0 else 0.0
        kb = 1.0 - variance / sects if sects > variance and sects > 0.0 else 0.0
        self.range_cma = ka * sma + (1.0 - ka) * previous_cma
        self.range_cts = kb * source + (1.0 - kb) * previous_cts
        return self.range_cts > self.range_cma, self.range_cts < self.range_cma

    def _update_psar(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Update a standard Parabolic SAR with the source parameters."""
        if len(self.highs) < 2:
            return False, False
        if self.psar is None:
            self.psar_up = close >= self.closes[-2]
            self.psar = min(self.lows[-2], low) if self.psar_up else max(self.highs[-2], high)
            self.psar_ep = max(self.highs[-2], high) if self.psar_up else min(self.lows[-2], low)
        else:
            assert self.psar_ep is not None
            candidate = self.psar + self.psar_af * (self.psar_ep - self.psar)
            if self.psar_up:
                prior_lows = list(self.lows)[-3:-1]
                candidate = min(candidate, *prior_lows)
                if low < candidate:
                    self.psar_up = False
                    candidate = self.psar_ep
                    self.psar_ep = low
                    self.psar_af = float(self.config.sar_start)
                elif high > self.psar_ep:
                    self.psar_ep = high
                    self.psar_af = min(self.config.sar_maximum, self.psar_af + self.config.sar_increment)
            else:
                prior_highs = list(self.highs)[-3:-1]
                candidate = max(candidate, *prior_highs)
                if high > candidate:
                    self.psar_up = True
                    candidate = self.psar_ep
                    self.psar_ep = high
                    self.psar_af = float(self.config.sar_start)
                elif low < self.psar_ep:
                    self.psar_ep = low
                    self.psar_af = min(self.config.sar_maximum, self.psar_af + self.config.sar_increment)
            self.psar = candidate
        return self.psar < close, self.psar >= close

    def _update_delta(self, open_price: float, high: float, low: float, close: float, previous_close: float | None) -> tuple[bool, bool]:
        """Update cumulative volume delta using the original power formulas."""
        if previous_close is None:
            return False, False
        if close < open_price:
            bull_power = max(high - previous_close, close - low) if previous_close < open_price else max(high - open_price, close - low)
            bear_power = max(previous_close - open_price, high - low) if previous_close > open_price else high - low
        elif close > open_price:
            bull_power = high - low if previous_close > open_price else max(open_price - previous_close, high - low)
            bear_power = max(previous_close - low, high - close) if previous_close > open_price else max(open_price - low, high - close)
        elif high - close > close - low:
            bull_power = max(high - previous_close, close - low) if previous_close < open_price else high - open_price
            bear_power = max(previous_close - open_price, high - low) if previous_close > open_price else high - low
        elif high - close < close - low:
            bull_power = high - low if previous_close > open_price else max(open_price - previous_close, high - low)
            bear_power = max(previous_close - low, high - close) if previous_close > open_price else open_price - low
        else:
            bull_power = max(high - open_price, close - low) if previous_close > open_price else max(open_price - previous_close, high - low) if previous_close < open_price else high - low
            bear_power = max(previous_close - open_price, high - low) if previous_close > open_price else max(open_price - low, high - close) if previous_close < open_price else high - low
        total = bull_power + bear_power
        if total <= 0.0:
            return False, False
        delta = (bull_power - bear_power) / total * self.volumes[-1]
        self.cvd += delta
        self.cvd_values.append(self.cvd)
        average = self._sma(self.cvd_values, self.config.delta_length)
        if average is None:
            return False, False
        return self.cvd > average, self.cvd < average

    def update(self, bar: SourceBar) -> SignalFlags | None:
        """Update all indicators and return comparable entry flags when ready."""
        open_price = bar.open
        high = bar.high
        low = bar.low
        close = bar.close
        volume = bar.volume
        previous_high = self.highs[-1] if self.highs else None
        previous_low = self.lows[-1] if self.lows else None
        previous_close = self.closes[-1] if self.closes else None
        source = (open_price + high + low + close) / 4.0
        self.opens.append(open_price)
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        self.sources.append(source)
        self.volumes.append(volume)

        adx_up, adx_down = self._update_adx(high, low, previous_high, previous_low, previous_close)
        range_up, range_down = self._update_range(source)
        sar_up, sar_down = self._update_psar(high, low, close)
        rsi = self._update_rsi(close, previous_close)
        twap = self._sma(self.sources, self.config.twap_smoothing)

        fast = self.fast_ema.update(source)
        slow = self.slow_ema.update(source)
        macd = None if fast is None or slow is None else fast - slow
        if macd is not None:
            self.macd_values.append(macd)
        macd_signal = self._sma(self.macd_values, self.config.macd_signal_length)
        delta_up, delta_down = self._update_delta(open_price, high, low, close, previous_close)
        volume_average = self._sma(self.volumes, self.config.volume_length)
        ma5 = self._sma(self.closes, 5)
        ma30 = self._sma(self.closes, 30)

        vwma = None
        if len(self.sources) >= self.config.ma_speed_length:
            source_window = list(self.sources)[-self.config.ma_speed_length:]
            volume_window = list(self.volumes)[-self.config.ma_speed_length:]
            total_volume = sum(volume_window)
            if total_volume > 0.0:
                vwma = sum(item * item_volume for item, item_volume in zip(source_window, volume_window, strict=True)) / total_volume
        ma_speed = None if vwma is None or self.previous_vwma is None or self.previous_vwma == 0.0 else (vwma / self.previous_vwma - 1.0) * 100.0
        if vwma is not None:
            self.previous_vwma = vwma

        momentum = None
        if len(self.opens) >= self.config.momentum_length:
            prior_opens = list(self.opens)[-self.config.momentum_length:-1]
            momentum = float(sum(1 if close > item else -1 if close < item else 0 for item in prior_opens))
        momentum_ema = None if momentum is None else self.momentum_ema.update(momentum)
        momentum_main = None if momentum_ema is None else self.momentum_main.update(momentum_ema)
        momentum_signal = None if momentum_main is None else self.momentum_signal.update(momentum_main)

        jma_up = jma_down = False
        if len(self.closes) > self.config.jma_length + 1:
            delayed = self.closes[-2]
            jsa = (delayed + self.closes[-2 - self.config.jma_length]) / 2.0
            jma_up = delayed > jsa
            jma_down = delayed < jsa

        required = (rsi, twap, macd, macd_signal, volume_average, ma5, ma30, ma_speed, momentum_main, momentum_signal)
        if any(value is None for value in required):
            return None
        assert rsi is not None and twap is not None and macd is not None and macd_signal is not None
        assert volume_average is not None and ma5 is not None and ma30 is not None
        assert ma_speed is not None and momentum_main is not None and momentum_signal is not None
        return SignalFlags(
            adx_up=adx_up,
            adx_down=adx_down,
            volume=volume > self.config.volume_trigger * volume_average,
            sar_up=sar_up,
            sar_down=sar_down,
            rsi_long=rsi < 70.0,
            rsi_short=rsi > 30.0,
            macd_up=macd > macd_signal,
            macd_down=macd < macd_signal,
            delta_up=delta_up,
            delta_down=delta_down,
            ma_up=ma5 > ma30,
            ma_down=ma5 < ma30,
            ma_speed_up=ma_speed > 0.0,
            ma_speed_down=ma_speed < 0.0,
            twap_up=source > twap,
            jma_up=jma_up,
            jma_down=jma_down,
            range_up=range_up,
            range_down=range_down,
            momentum_up=momentum_main > momentum_signal,
            momentum_down=momentum_main < momentum_signal,
        )

    def reset(self) -> None:
        """Reset the complete indicator collection."""
        config = self.config
        self.__init__(config)


class BtcUsdtPerpBotConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 365126 multi-indicator strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "45-MINUTE-LAST-INTERNAL"
    adx_length: PositiveInt = 11
    adx_threshold: PositiveFloat = 12.0
    range_length: PositiveInt = 13
    range_multiplier: PositiveFloat = 1.0
    sar_start: float = 0.0
    sar_increment: PositiveFloat = 0.006
    sar_maximum: PositiveFloat = 1.0
    rsi_length: PositiveInt = 70
    twap_smoothing: PositiveInt = 10
    jma_length: PositiveInt = 4
    macd_fast_length: PositiveInt = 25
    macd_slow_length: PositiveInt = 50
    macd_signal_length: PositiveInt = 9
    delta_length: PositiveInt = 45
    volume_length: PositiveInt = 100
    volume_trigger: PositiveFloat = 1.5
    ma_speed_length: PositiveInt = 51
    momentum_length: PositiveInt = 45
    momentum_calc_length: PositiveInt = 12
    momentum_smooth_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 3.6
    take_profit_pct: PositiveFloat = 0.8
    warmup_days: PositiveInt = 7
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class BtcUsdtPerpBot(Strategy):
    """Faithful bar-based migration of FMZ strategy 365126."""

    def __init__(self, config: BtcUsdtPerpBotConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if not 0.0 <= config.sar_start <= config.sar_maximum:
            raise ValueError("sar_start must be between zero and sar_maximum")
        if config.sar_increment > config.sar_maximum:
            raise ValueError("sar_increment must not exceed sar_maximum")
        if config.momentum_length < 2:
            raise ValueError("momentum_length must be at least two")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        source_seconds = int(config.bar_type.spec.timedelta.total_seconds())
        if source_seconds <= 0 or 45 * 60 % source_seconds != 0:
            raise ValueError("bar_type must divide the source 45-minute timeframe exactly")
        self.indicators = SourceIndicators(config)
        self._bucket: int | None = None
        self._aggregate: SourceBar | None = None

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
            self._accumulate(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._accumulate(bar, allow_orders=True)

    def _accumulate(self, bar: Bar, *, allow_orders: bool) -> None:
        """Build exact 45-minute bars from the catalog's five-minute source bars."""
        source_ns = int(self.signal_bar_type.spec.timedelta.total_seconds() * 1_000_000_000)
        bucket_ns = 45 * 60 * 1_000_000_000
        bucket = (bar.ts_event - source_ns) // bucket_ns
        current = SourceBar(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        if self._bucket is None or self._aggregate is None:
            self._bucket = bucket
            self._aggregate = current
            return
        if bucket == self._bucket:
            self._aggregate = SourceBar(
                open=self._aggregate.open,
                high=max(self._aggregate.high, current.high),
                low=min(self._aggregate.low, current.low),
                close=current.close,
                volume=self._aggregate.volume + current.volume,
            )
            return
        completed = self._aggregate
        self._bucket = bucket
        self._aggregate = current
        self._process_source_bar(completed, allow_orders=allow_orders)

    def _process_source_bar(self, bar: SourceBar, *, allow_orders: bool) -> None:
        """Evaluate one completed 45-minute source bar and optionally trade it."""
        flags = self.indicators.update(bar)
        if flags is None or self._has_pending_orders():
            return
        if not allow_orders:
            return
        direction = signal_direction(flags)
        if direction is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction == "LONG" and is_long) or (direction == "SHORT" and is_short):
            return
        if is_long or is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(direction, bar.close)

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _position_quantity(self, price: float):
        """Size the source's percent-of-equity entry through shared managed sizing."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="btc-usdt-perp-bot", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="btc-usdt-perp-bot", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def _submit_entry(self, direction: str, price: float) -> None:
        """Submit a market entry with the source percentage stop and target."""
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        stop_factor = self.config.stop_loss_pct / 100.0
        target_factor = self.config.take_profit_pct / 100.0
        stop = price * (1.0 - stop_factor) if side == OrderSide.BUY else price * (1.0 + stop_factor)
        target = price * (1.0 + target_factor) if side == OrderSide.BUY else price * (1.0 - target_factor)
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_order_type=OrderType.LIMIT,
            tp_price=self.instrument.make_price(target),
            tp_post_only=False,
            sl_order_type=OrderType.STOP_MARKET,
            sl_trigger_price=self.instrument.make_price(stop),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.indicators.reset()
        self._bucket = None
        self._aggregate = None
