from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible WMA after a complete input window exists."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return the source HMA built from nested weighted moving averages."""
    if length < 1:
        raise ValueError("HMA length must be positive")
    half_length = max(1, length // 2)
    root_length = max(1, round(math.sqrt(length)))
    if len(values) < length + root_length - 1:
        return None
    synthetic: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        assert half is not None and full is not None
        synthetic.append(2.0 * half - full)
    return weighted_moving_average(synthetic, root_length)


class PineEma:
    """Track Pine's SMA-seeded exponential moving average."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("EMA length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            alpha = 2.0 / (self.length + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class WilderAverage:
    """Track Pine's SMA-seeded recursive moving average."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineRsi:
    """Track the source RSI with Wilder-smoothed gains and losses."""

    def __init__(self, length: int) -> None:
        self.previous: float | None = None
        self.gains = WilderAverage(length)
        self.losses = WilderAverage(length)

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        average_gain = self.gains.update(max(change, 0.0))
        average_loss = self.losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


class PineAtr:
    """Track true range and the source ATR recursion."""

    def __init__(self, length: int) -> None:
        self.previous_close: float | None = None
        self.average = WilderAverage(length)

    def update(self, *, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        return self.average.update(true_range)


@dataclass(frozen=True)
class SignalDecision:
    """Describe the completed bar decision as exits followed by a desired side."""

    close_long: bool = False
    close_short: bool = False
    desired_side: str | None = None


class BigSnapperSignal:
    """Translate completed bars into the source's stateful entries and exits."""

    def __init__(
        self,
        *,
        coloured_length: int,
        medium_length: int,
        supertrend_factor: float,
        supertrend_length: int,
        rsi_length: int,
        overbought: float,
        oversold: float,
        long_take_profit_rsi: float,
        short_take_profit_rsi: float,
        chaikin_ema_length: int,
        chaikin_roc_length: int,
        chaikin_trigger: float,
        entry_volatility_threshold: float,
        stop_range_factor: float,
    ) -> None:
        self.coloured_length = coloured_length
        self.supertrend_factor = supertrend_factor
        self.overbought = overbought
        self.oversold = oversold
        self.long_take_profit_rsi = long_take_profit_rsi
        self.short_take_profit_rsi = short_take_profit_rsi
        self.chaikin_roc_length = chaikin_roc_length
        self.chaikin_trigger = chaikin_trigger
        self.entry_volatility_threshold = entry_volatility_threshold
        self.stop_range_factor = stop_range_factor

        hma_capacity = coloured_length + round(math.sqrt(coloured_length)) + 2
        self.closes: deque[float] = deque(maxlen=hma_capacity)
        self.hma_values: deque[float] = deque(maxlen=3)
        self.medium_ema = PineEma(medium_length)
        self.range_ema = PineEma(chaikin_ema_length)
        self.range_ema_values: deque[float] = deque(maxlen=chaikin_roc_length + 1)
        self.rsi = PineRsi(rsi_length)
        self.atr = PineAtr(supertrend_length)

        self.colour_direction = 1
        self.supertrend_direction = 1
        self.previous_supertrend_up: float | None = None
        self.previous_supertrend_down: float | None = None
        self.previous_close: float | None = None
        self.previous_long_alignment = False
        self.previous_short_alignment = False

        self.long_buffer = False
        self.short_buffer = False
        self.trigger_long = False
        self.trigger_short = False
        self.longe = False
        self.shorte = False
        self.up = False
        self.down = False
        self.long_entry = 0.0
        self.short_entry = 0.0
        self.long_stop = 0.0
        self.stop_flag = False
        self.armed_overbought = False
        self.armed_oversold = False

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        trading_enabled: bool = True,
    ) -> SignalDecision:
        """Return exits and the persistent desired entry side for one completed bar."""
        medium = self.medium_ema.update(close)
        hma = self._update_hma(close)
        if hma is not None:
            self.hma_values.append(hma)
            if len(self.hma_values) == 3:
                current = self.hma_values[-1]
                previous = list(self.hma_values)[:-1]
                if current > max(previous):
                    self.colour_direction = 1
                elif current < min(previous):
                    self.colour_direction = -1

        supertrend = self._update_supertrend(high=high, low=low, close=close)
        long_alignment = supertrend is not None and self.colour_direction == 1 and supertrend == 1
        short_alignment = supertrend is not None and self.colour_direction == -1 and supertrend == -1
        long_alert = long_alignment and not self.previous_long_alignment
        short_alert = short_alignment and not self.previous_short_alignment
        self.previous_long_alignment = long_alignment
        self.previous_short_alignment = short_alignment

        volatility = self._update_chaikin(high=high, low=low)
        rsi = self.rsi.update(close)
        if rsi is not None and rsi > self.overbought:
            self.armed_overbought = True
        if rsi is not None and rsi < self.oversold:
            self.armed_oversold = True

        if not trading_enabled:
            return SignalDecision()

        if self.long_entry > 0.0 and low < self.long_stop:
            self.stop_flag = True

        close_long = (
            (self.armed_overbought and rsi is not None and rsi < self.long_take_profit_rsi)
            or self.shorte
            or self.stop_flag
        )
        close_short = (
            (self.armed_oversold and rsi is not None and rsi > self.short_take_profit_rsi)
            or self.longe
            or self.stop_flag
        )
        if close_long:
            self.up = False
            self.longe = False
            self.armed_overbought = False
            self.trigger_long = False
            self.stop_flag = False
            self.long_entry = 0.0
        if close_short:
            self.down = False
            self.shorte = False
            self.armed_oversold = False
            self.trigger_short = False
            self.stop_flag = False
            self.short_entry = 0.0

        if medium is not None and close < medium:
            self.trigger_long = False
            self.trigger_short = True
        elif medium is not None and close > medium:
            self.trigger_short = False
            self.trigger_long = True

        if long_alert:
            self.long_buffer = True
        if short_alert:
            self.short_buffer = True

        volatility_ready = volatility is not None and volatility > self.entry_volatility_threshold
        self.longe = self.long_buffer and self.trigger_long and volatility_ready
        self.shorte = self.short_buffer and self.trigger_short and volatility_ready

        if self.longe and close > open_price:
            self.up = True
            self.down = False
            self.long_entry = close
            self.long_stop = close - self.stop_range_factor * (high - low)
            self.short_entry = 0.0
            self.long_buffer = False
        if self.shorte and close < open_price:
            self.down = True
            self.up = False
            self.short_entry = close
            self.long_entry = 0.0
            self.long_stop = 0.0
            self.short_buffer = False

        desired_side = "LONG" if self.up else "SHORT" if self.down else None
        return SignalDecision(
            close_long=close_long,
            close_short=close_short,
            desired_side=desired_side,
        )

    def _update_hma(self, close: float) -> float | None:
        self.closes.append(close)
        return hull_moving_average(list(self.closes), self.coloured_length)

    def _update_chaikin(self, *, high: float, low: float) -> float | None:
        smoothed_range = self.range_ema.update(high - low)
        if smoothed_range is None:
            return None
        self.range_ema_values.append(smoothed_range)
        if len(self.range_ema_values) <= self.chaikin_roc_length:
            return None
        previous = self.range_ema_values[0]
        if previous == 0.0:
            return 0.0
        return 100.0 * (smoothed_range - previous) / previous

    def _update_supertrend(self, *, high: float, low: float, close: float) -> int | None:
        atr = self.atr.update(high=high, low=low, close=close)
        midpoint = (high + low) / 2.0
        if atr is None:
            self.previous_close = close
            return None

        raw_up = midpoint - self.supertrend_factor * atr
        raw_down = midpoint + self.supertrend_factor * atr
        if (
            self.previous_close is not None
            and self.previous_supertrend_up is not None
            and self.previous_close > self.previous_supertrend_up
        ):
            current_up = max(raw_up, self.previous_supertrend_up)
        else:
            current_up = raw_up
        if (
            self.previous_close is not None
            and self.previous_supertrend_down is not None
            and self.previous_close < self.previous_supertrend_down
        ):
            current_down = min(raw_down, self.previous_supertrend_down)
        else:
            current_down = raw_down

        if self.previous_supertrend_down is not None and close > self.previous_supertrend_down:
            self.supertrend_direction = 1
        elif self.previous_supertrend_up is not None and close < self.previous_supertrend_up:
            self.supertrend_direction = -1

        self.previous_supertrend_up = current_up
        self.previous_supertrend_down = current_down
        self.previous_close = close
        return self.supertrend_direction


class BigSnapperChaikinVolatilityTpRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 362055 bar strategy configuration with source numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "2-HOUR-LAST-INTERNAL"
    coloured_length: PositiveInt = 18
    medium_length: PositiveInt = 55
    supertrend_factor: PositiveFloat = 3.618
    supertrend_length: PositiveInt = 5
    rsi_length: PositiveInt = 11
    overbought: PositiveFloat = 70.0
    oversold: PositiveFloat = 30.0
    long_take_profit_rsi: PositiveFloat = 63.8
    short_take_profit_rsi: PositiveFloat = 36.2
    chaikin_ema_length: PositiveInt = 10
    chaikin_roc_length: PositiveInt = 12
    chaikin_trigger: float = 0.0
    entry_volatility_threshold: PositiveFloat = 3.5
    stop_range_factor: PositiveFloat = 0.7
    warmup_days: PositiveInt = 8
    max_total_exposure_fraction: PositiveFloat = 0.10


class BigSnapperChaikinVolatilityTpRsi(Strategy):
    """Trade the FMZ Big Snapper SuperTrend route with Chaikin and RSI exits."""

    def __init__(self, config: BigSnapperChaikinVolatilityTpRsiConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if not 0.0 < config.oversold < config.short_take_profit_rsi:
            raise ValueError("oversold must be below short_take_profit_rsi")
        if not config.long_take_profit_rsi < config.overbought < 100.0:
            raise ValueError("long_take_profit_rsi must be below overbought")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._pending_side: str | None = None

    def _new_signal(self) -> BigSnapperSignal:
        """Return a clean signal state for startup and engine resets."""
        return BigSnapperSignal(
            coloured_length=self.config.coloured_length,
            medium_length=self.config.medium_length,
            supertrend_factor=self.config.supertrend_factor,
            supertrend_length=self.config.supertrend_length,
            rsi_length=self.config.rsi_length,
            overbought=self.config.overbought,
            oversold=self.config.oversold,
            long_take_profit_rsi=self.config.long_take_profit_rsi,
            short_take_profit_rsi=self.config.short_take_profit_rsi,
            chaikin_ema_length=self.config.chaikin_ema_length,
            chaikin_roc_length=self.config.chaikin_roc_length,
            chaikin_trigger=self.config.chaikin_trigger,
            entry_volatility_threshold=self.config.entry_volatility_threshold,
            stop_range_factor=self.config.stop_range_factor,
        )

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
            self._update_signal(data, trading_enabled=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        decision = self._update_signal(bar, trading_enabled=True)
        if self._has_pending_orders():
            return
        if self._pending_side is not None:
            self._process_pending_side(close)
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (decision.close_long and is_long) or (decision.close_short and is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pending_side = decision.desired_side
            return
        if decision.desired_side is not None:
            if (decision.desired_side == "LONG" and is_short) or (decision.desired_side == "SHORT" and is_long):
                self._close_for_reversal(decision.desired_side)
                return
            if not is_long and not is_short:
                self._enter(decision.desired_side, close)

    def _update_signal(self, bar: Bar, *, trading_enabled: bool) -> SignalDecision:
        return self.signal.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            trading_enabled=trading_enabled,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: str, price: float) -> None:
        """Submit one managed-size entry after any opposing position is flat."""
        assert self.instrument is not None
        if not self.portfolio.is_flat(self.config.instrument_id):
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _close_for_reversal(self, side: str) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._pending_side = side

    def _process_pending_side(self, price: float) -> bool:
        if self._pending_side is None or not self.portfolio.is_flat(self.config.instrument_id):
            return False
        side = self._pending_side
        self._pending_side = None
        self._enter(side, price)
        return True

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="big-snapper-chaikin-volatility-tp-rsi",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="big-snapper-chaikin-volatility-tp-rsi",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._pending_side = None
