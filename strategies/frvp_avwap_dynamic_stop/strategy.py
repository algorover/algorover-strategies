from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def crossed_over(previous_price: float, previous_level: float, price: float, level: float) -> bool:
    """Return whether price crossed strictly above a changing level."""
    return previous_price <= previous_level and price > level


def crossed_under(previous_price: float, previous_level: float, price: float, level: float) -> bool:
    """Return whether price crossed strictly below a changing level."""
    return previous_price >= previous_level and price < level


def evaluate_signal(
    *,
    previous_close: float,
    previous_avwap: float,
    close: float,
    avwap: float,
    ema: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
    macd_line: float,
    signal_line: float,
    volume: float,
    average_volume: float,
) -> tuple[bool, bool]:
    """Evaluate the source entry conditions after indicator warm-up."""
    volume_filter = volume > average_volume
    long_signal = (
        crossed_over(previous_close, previous_avwap, close, avwap)
        and close > ema
        and rsi > rsi_oversold
        and macd_line > signal_line
        and volume_filter
    )
    short_signal = (
        crossed_under(previous_close, previous_avwap, close, avwap)
        and close < ema
        and rsi < rsi_overbought
        and macd_line < signal_line
        and volume_filter
    )
    return long_signal, short_signal


class _WilderAtr:
    """Minimal Wilder ATR matching Pine's ta.atr initialization and smoothing."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._previous_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._pending.append(true_range)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + true_range) / self.length
        return self.value


STRATEGY_SLUG = "frvp-avwap-dynamic-stop"


class FrvpAvwapDynamicStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    avwap_length: PositiveInt = 50
    frvp_length: PositiveInt = 100
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    ema_length: PositiveInt = 200
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    trail_stop_multiplier: PositiveFloat = 2.0
    volume_sma_length: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    warmup_days: PositiveInt = 14


class FrvpAvwapDynamicStop(Strategy):
    """Session AVWAP crossover strategy with EMA, RSI, MACD, volume, and ATR exits.

    The source AVWAP resets at each UTC Binance session. Its AVWAP length and
    fixed-range midpoint inputs are retained even though neither value affects
    the Pine entry or exit expressions. A fixed ATR stop and a favorable-extreme
    ATR trail manage each position without adding a profit target.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replacing
    the legacy 10% ``notional_fraction``). A reversal closes reduce-only first
    and opens the new side only once flat with no working orders. A stop hit
    cancels orders and latches reduce-only closes until actually flat. A
    position found without stop state (restart) rebuilds the ATR stop from
    ``avg_px_open``, or is closed reduce-only when the ATR is not ready.
    """

    def __init__(self, config: FrvpAvwapDynamicStopConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_multiplier < 0.01 or config.trail_stop_multiplier < 0.01:
            raise ValueError("atr_multiplier and trail_stop_multiplier must be >= 0.01")
        self._pending_reversal: tuple[OrderSide, float, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_sma_length))
        self._highs: deque[float] = deque(maxlen=int(config.frvp_length))
        self._lows: deque[float] = deque(maxlen=int(config.frvp_length))
        self._session: int | None = None
        self._session_price_volume = 0.0
        self._session_volume = 0.0
        self._previous_close: float | None = None
        self._previous_avwap: float | None = None
        self._stop_price = 0.0
        self._trail_distance = 0.0
        self._favorable_extreme = 0.0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        instrument_id = self.config.instrument_id
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending:
            self._run_exit_latch(is_long, is_short)
            self._advance(bar)
            return
        if (is_long or is_short) and self._stop_price <= 0.0 and not self._rebuild_stop_from_fill(is_long):
            # No recorded stop and no ATR distance: fail closed.
            self._run_exit_latch(is_long, is_short)
            self._advance(bar)
            return
        if self._stop_reached(bar, is_long=is_long, is_short=is_short):
            # Source returns before updating indicators on the stop bar.
            self._run_exit_latch(is_long, is_short)
            self._clear_exit_state()
            return
        self._update_trailing_stop(bar, is_long=is_long, is_short=is_short)
        signals = self._advance(bar)
        if signals is None:
            return
        long_signal, short_signal, atr_value = signals
        close = bar.close.as_double()
        if long_signal and is_short:
            self._reverse(OrderSide.BUY, close, atr_value)
        elif short_signal and is_long:
            self._reverse(OrderSide.SELL, close, atr_value)
        elif self._has_pending():
            return
        elif long_signal and not is_long:
            self._enter(OrderSide.BUY, close, atr_value)
        elif short_signal and not is_short:
            self._enter(OrderSide.SELL, close, atr_value)

    def _advance(self, bar: Bar) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        session = int(bar.ts_event) // 86_400_000_000_000
        if session != self._session:
            self._session = session
            self._session_price_volume = 0.0
            self._session_volume = 0.0
        self._session_price_volume += close * volume
        self._session_volume += volume
        avwap = self._session_price_volume / self._session_volume if self._session_volume else close

        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        atr_value = self._atr.update(high, low, close)
        self._volumes.append(volume)
        self._highs.append(high)
        self._lows.append(low)

        if not (
            self._ema.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and atr_value is not None
        ):
            self._previous_close = close
            self._previous_avwap = avwap
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized or len(self._volumes) < self._volumes.maxlen:
            self._previous_close = close
            self._previous_avwap = avwap
            return None
        if self._previous_close is None or self._previous_avwap is None:
            self._previous_close = close
            self._previous_avwap = avwap
            return None

        average_volume = sum(self._volumes) / len(self._volumes)
        long_signal, short_signal = evaluate_signal(
            previous_close=self._previous_close,
            previous_avwap=self._previous_avwap,
            close=close,
            avwap=avwap,
            ema=float(self._ema.value),
            rsi=float(self._rsi.value),
            rsi_overbought=float(self.config.rsi_overbought),
            rsi_oversold=float(self.config.rsi_oversold),
            macd_line=macd_line,
            signal_line=float(self._macd_signal.value),
            volume=volume,
            average_volume=average_volume,
        )
        self._previous_close = close
        self._previous_avwap = avwap
        return long_signal, short_signal, atr_value

    def _stop_reached(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        if is_long:
            return bar.low.as_double() <= self._stop_price
        if is_short:
            return bar.high.as_double() >= self._stop_price
        return False

    def _update_trailing_stop(self, bar: Bar, *, is_long: bool, is_short: bool) -> None:
        if self._trail_distance <= 0.0:
            return
        if is_long:
            self._favorable_extreme = max(self._favorable_extreme, bar.high.as_double())
            self._stop_price = max(self._stop_price, self._favorable_extreme - self._trail_distance)
        elif is_short:
            if self._favorable_extreme <= 0.0:
                self._favorable_extreme = bar.low.as_double()
            else:
                self._favorable_extreme = min(self._favorable_extreme, bar.low.as_double())
            self._stop_price = min(self._stop_price, self._favorable_extreme + self._trail_distance)

    def _set_exit_state(self, side: OrderSide, close: float, atr_value: float) -> None:
        self._trail_distance = atr_value * float(self.config.trail_stop_multiplier)
        self._favorable_extreme = close
        if side == OrderSide.BUY:
            self._stop_price = close - atr_value * float(self.config.atr_multiplier)
        else:
            self._stop_price = close + atr_value * float(self.config.atr_multiplier)

    def _clear_exit_state(self) -> None:
        self._stop_price = 0.0
        self._trail_distance = 0.0
        self._favorable_extreme = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _rebuild_stop_from_fill(self, is_long: bool) -> bool:
        """Rebuild the ATR stop from the actual average fill after a restart."""
        positions = self._open_positions()
        atr_value = self._atr.value
        if not positions or atr_value is None or atr_value <= 0.0:
            return False
        average = max(float(p.avg_px_open) for p in positions)
        if average <= 0.0:
            return False
        self._set_exit_state(OrderSide.BUY if is_long else OrderSide.SELL, average, atr_value)
        return True

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if not self._open_positions():
            self._clear_exit_state()
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _reverse(self, side: OrderSide, price: float, atr_value: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price, atr_value)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float, atr_value: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self._set_exit_state(side, price, atr_value)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._volumes.clear()
        self._highs.clear()
        self._lows.clear()
        self._session = None
        self._session_price_volume = 0.0
        self._session_volume = 0.0
        self._previous_close = None
        self._previous_avwap = None
        self._clear_exit_state()
        self._pending_reversal = None
        self._exit_pending = False
