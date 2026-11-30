from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BollingerLowsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the four-hour FMZ Bollinger-lows migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    bollinger_length: PositiveInt = 30
    bollinger_multiplier: PositiveFloat = 2.0
    event_window: PositiveInt = 100
    shadow_window: PositiveInt = 28
    shadow_smoothing: PositiveInt = 14
    trend_ema_length: PositiveInt = 20
    atr_period: PositiveInt = 20
    reversal_factor: PositiveFloat = 0.001
    trade_size: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.005
    max_total_exposure_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 30


class _RollingPopulationDeviation:
    """Maintain Pine-compatible population deviation for a fixed window."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.length:
            return None
        mean = sum(self.values) / self.length
        variance = sum((item - mean) ** 2 for item in self.values) / self.length
        return math.sqrt(variance)

    def reset(self) -> None:
        self.values.clear()


class _PineEma:
    """Seed an EMA with an SMA, matching Pine v4 ema warm-up behavior."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.alpha = 2.0 / (length + 1.0)
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class _PineRma:
    """Seed Wilder smoothing with an SMA, matching Pine v4 atr."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
            return self.value
        self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class _BollingerLowsModel:
    """Evaluate the source series and return 1, -1, or 0 for each bar."""

    def __init__(self, config: BollingerLowsStrategyConfig) -> None:
        self.config = config
        self.source_ema = _PineEma(config.bollinger_length)
        self.source_deviation = _RollingPopulationDeviation(config.bollinger_length)
        self.price_spread_deviation = _RollingPopulationDeviation(config.shadow_window)
        self.volume_spread_deviation = _RollingPopulationDeviation(config.shadow_window)
        self.trend_ema = _PineEma(config.trend_ema_length)
        self.atr = _PineRma(config.atr_period)
        self.vp_sma_values: deque[float] = deque(maxlen=config.shadow_smoothing)
        self.long_entries: deque[float] = deque(maxlen=config.event_window)
        self.short_entries: deque[float] = deque(maxlen=config.event_window)
        self.cumulative_spread_volume = 0.0
        self.previous_source: float | None = None
        self.previous_lower: float | None = None
        self.previous_upper: float | None = None
        self.last_open_long: float | None = None
        self.last_open_short: float | None = None
        self.previous_close: float | None = None
        self.bar_count = 0
        self.trend = 0
        self.hb = 0.0
        self.hl = 0.0
        self.lb = 0.0
        self.l1 = 0.0
        self.previous_v: float | None = None
        self.previous_lowb: float | None = None
        self.previous_highb: float | None = None

    @staticmethod
    def _crossed_above(previous: float | None, current: float, previous_ref: float | None, ref: float) -> bool:
        return previous is not None and previous_ref is not None and current > ref and previous <= previous_ref

    @staticmethod
    def _crossed_below(previous: float | None, current: float, previous_ref: float | None, ref: float) -> bool:
        return previous is not None and previous_ref is not None and current < ref and previous >= previous_ref

    def update(self, *, open_: float, high: float, low: float, close: float) -> int:
        """Consume one OHLC bar and return the source entry direction."""
        source = close
        mean = self.source_ema.update(source)
        deviation = self.source_deviation.update(source)
        lower = None if mean is None or deviation is None else mean - self.config.bollinger_multiplier * deviation
        upper = None if mean is None or deviation is None else mean + self.config.bollinger_multiplier * deviation

        if lower is not None and self._crossed_above(self.previous_source, source, self.previous_lower, lower):
            self.last_open_long = close
        if upper is not None and self._crossed_below(self.previous_source, source, self.previous_upper, upper):
            self.last_open_short = close
        if self.last_open_long is not None:
            self.long_entries.append(self.last_open_long)
        if self.last_open_short is not None:
            self.short_entries.append(self.last_open_short)
        lowb = min(self.long_entries) if self.long_entries else None
        highb = max(self.short_entries) if self.short_entries else None

        spread_volume = ((close - open_) * 100.0) * source
        self.cumulative_spread_volume += spread_volume
        vp = spread_volume + self.cumulative_spread_volume
        self.vp_sma_values.append(vp)
        smooth = None
        if len(self.vp_sma_values) == self.config.shadow_smoothing:
            smooth = sum(self.vp_sma_values) / self.config.shadow_smoothing
        price_spread = self.price_spread_deviation.update(high - low)
        volume_spread = None if smooth is None else self.volume_spread_deviation.update(vp - smooth)

        out = None
        if price_spread is not None and volume_spread is not None and volume_spread != 0.0:
            shadow = (vp - smooth) / volume_spread * price_spread  # type: ignore[operator]
            out = high + shadow if shadow > 0.0 else low + shadow
        yp = None if out is None else self.trend_ema.update(out)

        true_range = high - low
        if self.previous_close is not None:
            true_range = max(true_range, abs(high - self.previous_close), abs(low - self.previous_close))
        atr = self.atr.update(true_range)
        self.previous_close = close

        v = None
        if self.bar_count == 0:
            self.l1 = close
            self.hl = close
        if yp is not None and atr is not None:
            x = yp - atr
            n = yp + atr
            if self.bar_count == 0:
                self.lb = n
                self.hb = x
                self.l1 = close
                self.hl = close
            elif self.bar_count == 1:
                if x >= self.hb:
                    self.hb = x
                    self.hl = close
                    self.trend = 1
                else:
                    self.lb = n
                    self.l1 = close
                    self.trend = -1
            elif self.trend > 0:
                self.hl = max(self.hl, close)
                if x >= self.hb:
                    self.hb = x
                elif n < self.hb - self.hb * self.config.reversal_factor:
                    self.lb = n
                    self.l1 = close
                    self.trend = -1
            else:
                self.l1 = min(self.l1, close)
                if n <= self.lb:
                    self.lb = n
                elif x > self.lb + self.lb * self.config.reversal_factor:
                    self.hb = x
                    self.hl = close
                    self.trend = 1
            v = self.hb if self.trend == 1 else self.lb if self.trend == -1 else None
        self.bar_count += 1

        signal = 0
        if v is not None and lowb is not None and self._crossed_above(self.previous_v, v, self.previous_lowb, lowb):
            signal = 1
        elif v is not None and highb is not None and self._crossed_below(self.previous_v, v, self.previous_highb, highb):
            signal = -1

        self.previous_source = source
        self.previous_lower = lower
        self.previous_upper = upper
        self.previous_v = v
        self.previous_lowb = lowb
        self.previous_highb = highb
        return signal


class BollingerLowsStrategy(Strategy):
    """Execute FMZ Bollinger-lows entries and reverse on opposite signals."""

    def __init__(self, config: BollingerLowsStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.model = _BollingerLowsModel(config)
        self._bars_in_position = 0
        self._pending_direction = 0
        self._pending_size_multiplier = 1.0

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
            self._update_model(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_model(bar)
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        current_side = self._current_direction()
        close = bar.close.as_double()
        if current_side:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                stop_pct = float(self.config.stop_loss_pct) / 100.0
                stopped = (current_side > 0 and close <= entry * (1.0 - stop_pct)) or (
                    current_side < 0 and close >= entry * (1.0 + stop_pct)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    self._pending_direction = 0
                    return
            if signal and signal != current_side:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._pending_direction = signal
                self._pending_size_multiplier = 2.0
                self._bars_in_position = 0
            return
        target = self._pending_direction or signal
        if not target:
            return
        size_multiplier = self._pending_size_multiplier if self._pending_direction else 1.0
        self._pending_direction = 0
        self._pending_size_multiplier = 1.0
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        self._submit_market_order(side, close, size_multiplier)

    def _update_model(self, bar: Bar) -> int:
        return self.model.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _current_direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_order(self, side: OrderSide, price: float, size_multiplier: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction) * float(self.config.trade_size) * size_multiplier,
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-lows", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-lows", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                "actual_notional":minimums.actual_notional})
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model = _BollingerLowsModel(self.config)
        self._bars_in_position = 0
        self._pending_direction = 0
        self._pending_size_multiplier = 1.0
