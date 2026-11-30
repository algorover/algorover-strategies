from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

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


PositionSide = Literal[-1, 0, 1]


class SimpleMovingAverage:
    """Return a value after a complete source-compatible window is available."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    @property
    def value(self) -> float | None:
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        return self.value

    def reset(self) -> None:
        self._values.clear()


class ExponentialMovingAverage:
    """Reproduce Pine EMA initialization from the first non-null input."""

    def __init__(self, period: int) -> None:
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class WilderAverage:
    """Reproduce Pine RMA with a simple-average seed."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
            return self.value
        self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class PineRsi:
    """Calculate Pine RSI and expose values on the zero-to-one-hundred scale."""

    def __init__(self, period: int) -> None:
        self._up = WilderAverage(period)
        self._down = WilderAverage(period)
        self._previous: float | None = None
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self._previous is not None:
            change = value - self._previous
            up = self._up.update(max(change, 0.0))
            down = self._down.update(max(-change, 0.0))
            if up is not None and down is not None:
                self.value = 100.0 if down == 0.0 else 0.0 if up == 0.0 else 100.0 - 100.0 / (1.0 + up / down)
        self._previous = value
        return self.value

    def reset(self) -> None:
        self._up.reset()
        self._down.reset()
        self._previous = None
        self.value = None


class WeightedMovingAverage:
    """Calculate a full-window linearly weighted moving average."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)
        self._denominator = period * (period + 1) / 2.0

    def update(self, value: float | None) -> float | None:
        if value is None:
            return None
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(weight * item for weight, item in enumerate(self._values, 1)) / self._denominator

    def reset(self) -> None:
        self._values.clear()


class HullMovingAverage:
    """Calculate Pine HMA as WMA(2*WMA(n/2)-WMA(n), sqrt(n))."""

    def __init__(self, period: int) -> None:
        self._half = WeightedMovingAverage(max(1, period // 2))
        self._full = WeightedMovingAverage(period)
        self._final = WeightedMovingAverage(max(1, round(sqrt(period))))
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        difference = None if half is None or full is None else 2.0 * half - full
        self.value = self._final.update(difference)
        return self.value

    def reset(self) -> None:
        self._half.reset()
        self._full.reset()
        self._final.reset()
        self.value = None


class MasanakamuraAdx:
    """Reproduce the source's recursive DM sums followed by a simple DX average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._dx = SimpleMovingAverage(period)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._tr_sum = 0.0
        self._plus_sum = 0.0
        self._minus_sum = 0.0
        self.plus: float | None = None
        self.minus: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        previous_close = 0.0 if self._previous_close is None else self._previous_close
        previous_high = 0.0 if self._previous_high is None else self._previous_high
        previous_low = 0.0 if self._previous_low is None else self._previous_low
        true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        up = high - previous_high
        down = previous_low - low
        plus_dm = max(up, 0.0) if up > down else 0.0
        minus_dm = max(down, 0.0) if down > up else 0.0
        self._tr_sum = self._tr_sum - self._tr_sum / self._period + true_range
        self._plus_sum = self._plus_sum - self._plus_sum / self._period + plus_dm
        self._minus_sum = self._minus_sum - self._minus_sum / self._period + minus_dm
        if self._tr_sum > 0.0:
            self.plus = 100.0 * self._plus_sum / self._tr_sum
            self.minus = 100.0 * self._minus_sum / self._tr_sum
            total = self.plus + self.minus
            if total > 0.0:
                self.value = self._dx.update(100.0 * abs(self.plus - self.minus) / total)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._dx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._tr_sum = 0.0
        self._plus_sum = 0.0
        self._minus_sum = 0.0
        self.plus = None
        self.minus = None
        self.value = None


class MomentumState:
    """Track the source momentum oscillator and its used nine-period DEMA."""

    def __init__(self, rsi_period: int, smooth_period: int) -> None:
        self._rsi = PineRsi(rsi_period)
        self._hma = HullMovingAverage(smooth_period)
        self._ema1 = ExponentialMovingAverage(9)
        self._ema2 = ExponentialMovingAverage(9)
        self.value: float | None = None

    def update(self, price: float) -> float | None:
        rsi = self._rsi.update(price)
        hma = self._hma.update(rsi)
        centered = None if hma is None else hma - 50.0
        ema1 = self._ema1.update(centered)
        ema2 = self._ema2.update(ema1)
        self.value = None if ema1 is None or ema2 is None else 2.0 * ema1 - ema2
        return self.value

    def reset(self) -> None:
        self._rsi.reset()
        self._hma.reset()
        self._ema1.reset()
        self._ema2.reset()
        self.value = None


class RsiMacdSignal:
    """Track the source's smoothed-RSI oscillator and final SMA signal."""

    def __init__(self, rsi_period: int, ema1_period: int, ema2_period: int, sma_period: int, signal_period: int) -> None:
        self._rsi = PineRsi(rsi_period)
        self._ema1 = ExponentialMovingAverage(ema1_period)
        self._ema2 = ExponentialMovingAverage(ema2_period)
        self._baseline = SimpleMovingAverage(sma_period)
        self._signal = SimpleMovingAverage(signal_period)
        self.value: float | None = None

    def update(self, price: float) -> float | None:
        rsi = self._rsi.update(price)
        smoothed = self._ema2.update(self._ema1.update(rsi))
        baseline = None if smoothed is None else self._baseline.update(smoothed)
        oscillator = None if smoothed is None or baseline is None else smoothed - baseline
        self.value = None if oscillator is None else self._signal.update(oscillator)
        return self.value

    def reset(self) -> None:
        self._rsi.reset()
        self._ema1.reset()
        self._ema2.reset()
        self._baseline.reset()
        self._signal.reset()
        self.value = None


def source_signal(
    *,
    plus_di: float,
    minus_di: float,
    adx: float,
    adx_threshold: float,
    rsi: float,
    volume: float,
    volume_average: float,
    relative_volume_trigger: float,
    momentum: float,
    macd_signal: float,
) -> PositionSide:
    """Return one for long, minus one for short, or zero for no source signal."""
    volume_ready = volume > relative_volume_trigger * volume_average
    if plus_di > minus_di and adx > adx_threshold and rsi < 70.0 and volume_ready and momentum > 5.0 and macd_signal > 0.0:
        return 1
    if plus_di < minus_di and adx > adx_threshold and rsi > 30.0 and volume_ready and momentum < -5.0 and macd_signal < 0.0:
        return -1
    return 0


def exit_levels(average_price: float, side: PositionSide, stop_loss_percent: float, take_profit_percent: float) -> tuple[float, float]:
    """Return the stop and take-profit prices, in that order, for an open side."""
    if side == 1:
        return average_price * (1.0 - stop_loss_percent / 100.0), average_price * (1.0 + take_profit_percent / 100.0)
    if side == -1:
        return average_price * (1.0 + stop_loss_percent / 100.0), average_price * (1.0 - take_profit_percent / 100.0)
    raise ValueError("side must represent an open position")


def exit_touched(high: float, low: float, stop: float, take_profit: float, side: PositionSide) -> bool:
    """Return whether a completed source bar touched either percentage exit."""
    if side == 1:
        return low <= stop or high >= take_profit
    if side == -1:
        return high >= stop or low <= take_profit
    return False


STRATEGY_SLUG = "ethusdtperp-bot-30min"


class EthusdtperpBot30minConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 376260."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 16
    adx_threshold: PositiveFloat = 13.5
    rsi_length: PositiveInt = 30
    volume_ma_length: PositiveInt = 31
    relative_volume_trigger: PositiveFloat = 1.2
    momentum_rsi_length: PositiveInt = 14
    momentum_smooth_length: PositiveInt = 23
    macd_rsi_length: PositiveInt = 11
    macd_ema1_length: PositiveInt = 7
    macd_ema2_length: PositiveInt = 5
    macd_sma_length: PositiveInt = 9
    macd_signal_length: PositiveInt = 10
    stop_loss_percent: PositiveFloat = 4.3
    take_profit_percent: PositiveFloat = 1.6
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EthusdtperpBot30minStrategy(Strategy):
    """Bar strategy preserving the source's bidirectional indicator signals and exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy capital_base x entry_percent budget maps to
    ``order_fraction``). The source percentage stop-loss and take-profit are measured from
    the actual average entry price and close reduce-only through a latch until actually
    flat. An opposite signal closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders,
    instead of the source single netting reversal order.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch.
    """

    def __init__(self, config: EthusdtperpBot30minConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.adx = MasanakamuraAdx(config.adx_length)
        self.rsi = PineRsi(config.rsi_length)
        self.volume_average = SimpleMovingAverage(config.volume_ma_length)
        self.momentum = MomentumState(config.momentum_rsi_length, config.momentum_smooth_length)
        self.macd = RsiMacdSignal(
            config.macd_rsi_length,
            config.macd_ema1_length,
            config.macd_ema2_length,
            config.macd_sma_length,
            config.macd_signal_length,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = float(bar.volume.as_double())
        hl2 = (high + low) / 2.0
        ohlc4 = (bar.open.as_double() + high + low + close) / 4.0
        self.adx.update(high, low, close)
        rsi = self.rsi.update(hl2)
        volume_average = self.volume_average.update(volume)
        momentum = self.momentum.update(ohlc4)
        macd_signal = self.macd.update(ohlc4)
        if not allow_orders:
            return
        side, average_price = self._position_state()
        in_position = side != 0
        exit_now = in_position and self._exit_touched(high, low, side, average_price)
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            side, in_position = 0, False
        target = self._target(volume, rsi, volume_average, momentum, macd_signal)
        if target is None or target == 0 or target == side or self._has_pending():
            return
        order_side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (order_side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(order_side, close)

    def _target(self, volume, rsi, volume_average, momentum, macd_signal) -> PositionSide | None:
        """Return the source signal once every indicator is ready, else None."""
        if None in (self.adx.plus, self.adx.minus, self.adx.value, rsi, volume_average, momentum, macd_signal):
            return None
        return source_signal(
            plus_di=self.adx.plus,
            minus_di=self.adx.minus,
            adx=self.adx.value,
            adx_threshold=self.config.adx_threshold,
            rsi=rsi,
            volume=volume,
            volume_average=volume_average,
            relative_volume_trigger=self.config.relative_volume_trigger,
            momentum=momentum,
            macd_signal=macd_signal,
        )

    def _exit_touched(self, high: float, low: float, side: PositionSide, average_price: float | None) -> bool:
        """Source percentage exits from the actual average entry; unanchored positions exit."""
        if average_price is None or average_price <= 0.0:
            return True
        stop, take_profit = exit_levels(average_price, side, self.config.stop_loss_percent, self.config.take_profit_percent)
        pct = float(self.config.stop_loss_percent)
        # Scaled by 100 so an exact stop boundary touch is not lost to float rounding.
        if side == 1:
            stop_scaled = low * 100.0 <= average_price * (100.0 - pct)
        else:
            stop_scaled = high * 100.0 >= average_price * (100.0 + pct)
        return stop_scaled or exit_touched(high, low, stop, take_profit, side)

    def _position_state(self) -> tuple[PositionSide, float | None]:
        """Return the net side and quantity-weighted open price for this strategy."""
        side: PositionSide = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1 if self.portfolio.is_net_short(self.config.instrument_id) else 0
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        total_quantity = sum(position.quantity.as_double() for position in positions)
        if side == 0 or total_quantity == 0.0:
            return side, None
        average_price = sum(position.avg_px_open * position.quantity.as_double() for position in positions) / total_quantity
        return side, average_price

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.adx.reset()
        self.rsi.reset()
        self.volume_average.reset()
        self.momentum.reset()
        self.macd.reset()
        self._exit_pending = False
        self._deferred_entry = None
