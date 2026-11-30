from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trendhunter-mf-multi-timeframe-trend-strategy"
PRICE_MODES = frozenset({"Close", "Candle Body", "Full Candle"})
MONEY_FLOW_MA_TYPES = frozenset({"RMA", "SMA", "EMA", "WMA", "VWMA"})


class MovingAverageState:
    """Maintain a Pine-style moving average with an SMA seed for EMA and RMA."""

    def __init__(self, length: int, kind: str = "EMA") -> None:
        if length <= 0:
            raise ValueError("Moving average length must be positive")
        if kind not in MONEY_FLOW_MA_TYPES:
            raise ValueError(f"Unsupported moving average type: {kind}")
        self.length = length
        self.kind = kind
        self.values: deque[float] = deque(maxlen=length)
        self.weighted_values: deque[tuple[float, float]] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float, volume: float = 1.0) -> float | None:
        """Consume one value and return the current average after warm-up."""
        self.values.append(value)
        self.weighted_values.append((value, volume))
        if self.value is None:
            if len(self.values) < self.length:
                return None
            self.value = sum(self.values) / self.length
            if self.kind in {"EMA", "RMA"}:
                return self.value
        if self.kind == "SMA":
            self.value = sum(self.values) / self.length
        elif self.kind == "WMA":
            denominator = self.length * (self.length + 1) / 2
            self.value = sum((index + 1) * item for index, item in enumerate(self.values)) / denominator
        elif self.kind == "VWMA":
            total_volume = sum(item_volume for _, item_volume in self.weighted_values)
            self.value = (
                sum(item * item_volume for item, item_volume in self.weighted_values) / total_volume
                if total_volume
                else None
            )
        elif self.kind == "EMA":
            alpha = 2.0 / (self.length + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        elif self.kind == "RMA":
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class SupertrendState:
    """Reproduce the source ATR and trailing-band SuperTrend state."""

    def __init__(self, period: int, multiplier: float) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        if multiplier <= 0:
            raise ValueError("SuperTrend multiplier must be positive")
        self.period = period
        self.multiplier = multiplier
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[float, float, int] | None:
        """Return `(up, down, trend)` or None while ATR is warming up."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        previous_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        raw_up = (high + low) / 2.0 - self.multiplier * self.atr
        raw_down = (high + low) / 2.0 + self.multiplier * self.atr
        if self.up is None or self.down is None or previous_close is None:
            self.up = raw_up
            self.down = raw_down
        else:
            previous_up = self.up
            previous_down = self.down
            self.up = max(raw_up, previous_up) if previous_close > previous_up else raw_up
            self.down = min(raw_down, previous_down) if previous_close < previous_down else raw_down
            if self.trend == -1 and close > previous_down:
                self.trend = 1
            elif self.trend == 1 and close < previous_up:
                self.trend = -1
        return self.up, self.down, self.trend


class TrendHunterIndicators:
    """Calculate the source indicators and retain displaced cloud values."""

    def __init__(self, config: TrendHunterMfStrategyConfig) -> None:
        self.config = config
        self.ema = MovingAverageState(config.ema_length, "EMA")
        self.supertrend = SupertrendState(config.atr_period, config.supertrend_multiplier)
        self.highs: deque[float] = deque(maxlen=max(config.conversion_period, config.base_period, config.lagging_period))
        self.lows: deque[float] = deque(maxlen=max(config.conversion_period, config.base_period, config.lagging_period))
        self.ssa_values: deque[float] = deque(maxlen=config.displacement + 1)
        self.ssb_values: deque[float] = deque(maxlen=config.displacement + 1)
        self.wave_esa = MovingAverageState(config.wave_channel_length, "EMA")
        self.wave_deviation = MovingAverageState(config.wave_channel_length, "EMA")
        self.wave_tci = MovingAverageState(config.wave_average_length, "EMA")
        self.wave_signal: deque[float] = deque(maxlen=3)
        self.money_flow = MovingAverageState(config.money_flow_length, config.money_flow_ma_type)
        self.previous_ema: float | None = None

    def _midpoint(self, length: int) -> float | None:
        if len(self.highs) < length:
            return None
        highs = list(self.highs)[-length:]
        lows = list(self.lows)[-length:]
        return (max(highs) + min(lows)) / 2.0

    def update(self, bar: BarValues) -> IndicatorValues:
        """Return the indicator snapshot produced by one completed source bar."""
        current_ema = self.ema.update(bar.close)
        smoothed_ema = self.previous_ema
        self.previous_ema = current_ema
        supertrend = self.supertrend.update(bar.high, bar.low, bar.close)
        self.highs.append(bar.high)
        self.lows.append(bar.low)
        conversion = self._midpoint(self.config.conversion_period)
        base = self._midpoint(self.config.base_period)
        span_b = self._midpoint(self.config.lagging_period)
        if conversion is not None and base is not None and span_b is not None:
            self.ssa_values.append((conversion + base) / 2.0)
            self.ssb_values.append(span_b)
        cloud_top: float | None = None
        cloud_bottom: float | None = None
        if len(self.ssa_values) > self.config.displacement and len(self.ssb_values) > self.config.displacement:
            span_a = self.ssa_values[0]
            span_b_displaced = self.ssb_values[0]
            cloud_top = max(span_a, span_b_displaced)
            cloud_bottom = min(span_a, span_b_displaced)

        typical = (bar.high + bar.low + bar.close) / 3.0
        esa = self.wave_esa.update(typical)
        wave: float | None = None
        wave_signal: float | None = None
        if esa is not None:
            deviation = self.wave_deviation.update(abs(typical - esa))
            if deviation not in {None, 0.0}:
                wave = self.wave_tci.update((typical - esa) / (0.015 * deviation))
                if wave is not None:
                    self.wave_signal.append(wave)
                    if len(self.wave_signal) == 3:
                        wave_signal = sum(self.wave_signal) / 3.0

        money_flow: float | None = None
        candle_range = bar.high - bar.low
        if candle_range:
            average = self.money_flow.update((bar.close - bar.open) / candle_range, bar.volume)
            if average is not None:
                money_flow = average * self.config.money_flow_multiplier
        return IndicatorValues(
            ema=smoothed_ema,
            cloud_top=cloud_top,
            cloud_bottom=cloud_bottom,
            supertrend=supertrend,
            wave=wave,
            wave_signal=wave_signal,
            money_flow=money_flow,
        )


@dataclass(frozen=True)
class BarValues:
    """Pure OHLCV input used by indicator and signal unit tests."""

    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class IndicatorValues:
    """Indicator snapshot; SuperTrend contains `(up, down, trend)` when ready."""

    ema: float | None
    cloud_top: float | None
    cloud_bottom: float | None
    supertrend: tuple[float, float, int] | None
    wave: float | None
    wave_signal: float | None
    money_flow: float | None


def _price_matches(mode: str, direction: str, bar: BarValues, upper: float, lower: float) -> bool:
    if direction == "LONG":
        if mode == "Close":
            return bar.close > upper
        if mode == "Candle Body":
            return bar.open > upper and bar.close > upper
        return bar.low > upper and bar.high > upper
    if mode == "Close":
        return bar.close < lower
    if mode == "Candle Body":
        return bar.open < lower and bar.close < lower
    return bar.low < lower and bar.high < lower


def entry_signal(
    config: TrendHunterMfStrategyConfig,
    bar: BarValues,
    values: IndicatorValues,
) -> str | None:
    """Return the first source-ordered side whose enabled conditions all pass."""
    if values.supertrend is None or values.cloud_top is None or values.cloud_bottom is None:
        return None
    _, _, trend = values.supertrend
    for direction in ("LONG", "SHORT"):
        if direction == "LONG" and not config.enter_longs:
            continue
        if direction == "SHORT" and not config.enter_shorts:
            continue
        checks: list[bool] = []
        if config.price_outside_cloud:
            checks.append(_price_matches(config.price_action_mode, direction, bar, values.cloud_top, values.cloud_bottom))
        if config.price_above_below_ema:
            # The source labels this as an EMA check but compares against the cloud.
            checks.append(_price_matches(config.price_ema_mode, direction, bar, values.cloud_top, values.cloud_bottom))
        if config.supertrend_transitions:
            checks.append(trend == (1 if direction == "LONG" else -1))
        if config.ema_outside_cloud:
            checks.append(
                values.ema is not None
                and (values.ema > values.cloud_top or values.ema < values.cloud_bottom)
            )
        if config.ema_above_below_cloud:
            checks.append(
                values.ema is not None
                and (values.ema > values.cloud_top if direction == "LONG" else values.ema < values.cloud_bottom)
            )
        if config.money_flow_enabled:
            checks.append(
                values.money_flow is not None
                and (values.money_flow > 0 if direction == "LONG" else values.money_flow < 0)
            )
        if config.wavetrend_enabled:
            checks.append(
                values.wave is not None
                and values.wave_signal is not None
                and (values.wave > values.wave_signal if direction == "LONG" else values.wave < values.wave_signal)
            )
            if config.wavetrend_overbought_oversold:
                checks.append(
                    values.wave < config.overbought_level
                    if direction == "LONG"
                    else values.wave > config.oversold_level
                )
        if checks and all(checks):
            return direction
    return None


class TrendHunterMfStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 444971 parameters with the original representable defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    atr_period: PositiveInt = 10
    supertrend_multiplier: PositiveFloat = 3.0
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_period: PositiveInt = 52
    displacement: PositiveInt = 26
    wave_channel_length: PositiveInt = 9
    wave_average_length: PositiveInt = 12
    overbought_level: float = 60.0
    oversold_level: float = -60.0
    money_flow_length: PositiveInt = 60
    money_flow_multiplier: PositiveFloat = 190.0
    money_flow_ma_type: str = "SMA"
    enter_longs: bool = True
    enter_shorts: bool = True
    price_outside_cloud: bool = True
    price_action_mode: str = "Close"
    price_above_below_ema: bool = False
    price_ema_mode: str = "Close"
    supertrend_transitions: bool = True
    ema_outside_cloud: bool = True
    ema_above_below_cloud: bool = False
    money_flow_enabled: bool = False
    wavetrend_enabled: bool = False
    wavetrend_overbought_oversold: bool = False
    supertrend_exits: bool = True
    warmup_days: PositiveInt = 10
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.06431905
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0772


class TrendHunterMfStrategy(Strategy):
    """Bar-based migration of the one-hour TrendHunter w/MF strategy.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed
    0.01 BTC maps to ``order_fraction`` 0.06431905 (0.01 x median daily close 64319.05
    USDT over 2026-06-13..2026-09-11 / (1000 x leverage 10)). The source doubled the
    order quantity to reverse a net position; V3 closes reduce-only first and opens the
    new side only after ``on_position_closed`` proves the account flat. The SuperTrend
    exits are kept; the added ``stop_loss_pct`` (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry
    (``avg_px_open``), then latches (cancel orders, keep closing) until flat with nothing
    pending; a position without a strategy record is closed the same way.
    """

    def __init__(self, config: TrendHunterMfStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.price_action_mode not in PRICE_MODES or config.price_ema_mode not in PRICE_MODES:
            raise ValueError("Unsupported price comparison mode")
        if config.money_flow_ma_type not in MONEY_FLOW_MA_TYPES:
            raise ValueError(f"Unsupported money flow average: {config.money_flow_ma_type}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.indicators = TrendHunterIndicators(config)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        values = BarValues(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        indicators = self.indicators.update(values)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(values.high, values.low, is_long=is_long)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if indicators.supertrend is None or self._has_pending():
            return
        signal = entry_signal(self.config, values, indicators)
        if signal is not None:
            if (signal == "LONG" and is_long) or (signal == "SHORT" and is_short):
                return
            side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
            self._stage(side, values.close, opposite_open=is_short if signal == "LONG" else is_long)
            return
        if self.config.supertrend_exits:
            up, down, trend = indicators.supertrend
            if is_long and (values.close < up or trend == -1):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif is_short and (values.close > down or trend == 1):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.indicators = TrendHunterIndicators(self.config)
        self._exit_pending = False
        self._deferred_entry = None
