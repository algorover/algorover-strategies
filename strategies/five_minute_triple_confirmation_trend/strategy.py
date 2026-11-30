from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_above(previous_left: float | None, previous_right: float | None, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left is not None and previous_right is not None and previous_left <= previous_right and left > right


def crossed_below(previous_left: float | None, previous_right: float | None, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""
    return previous_left is not None and previous_right is not None and previous_left >= previous_right and left < right


def confirmed_signal(
    bullish_trend: bool,
    bearish_trend: bool,
    rsi: float,
    bullish_macd: bool,
    bearish_macd: bool,
    volume: float,
    volume_average: float,
    volume_multiplier: float,
    obv_trend: bool,
) -> tuple[bool, bool]:
    """Return ``(long_signal, short_signal)`` for the FMZ triple confirmation."""
    volume_spike = volume > volume_multiplier * volume_average
    long_signal = bullish_trend and rsi > 50.0 and bullish_macd and volume_spike and obv_trend
    short_signal = bearish_trend and rsi < 50.0 and bearish_macd and volume_spike and not obv_trend
    return long_signal, short_signal


class _Sma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period

    def reset(self) -> None:
        self.values.clear()


class _Ema:
    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class _Rma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
            return self.value
        self.value = ((self.period - 1.0) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


STRATEGY_SLUG = "five-minute-triple-confirmation-trend"


class FiveMinuteTripleConfirmationTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    volume_ma_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    obv_fast_length: PositiveInt = 5
    obv_slow_length: PositiveInt = 13
    volume_multiplier: PositiveFloat = 1.8
    atr_multiplier: PositiveFloat = 1.5
    risk_reward: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FiveMinuteTripleConfirmationTrend(Strategy):
    """Trade both directions when all FMZ confirmations occur on one bar.

    The source uses completed one-minute bars. Protective levels are initialized
    from the signal bar and recalculated after each later completed bar, matching
    the source strategy's repeated exit update.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Because the ATR levels are re-anchored to every completed
    bar, an added ``stop_loss_pct`` loss exit measured from the actual average entry price
    also closes the position. Every exit latches (cancel open orders, keep closing
    reduce-only) until flat with nothing pending. Reversals close first and open only from
    ``on_position_closed`` once flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch and flat-checked close-then-open reversal.
    """

    def __init__(self, config: FiveMinuteTripleConfirmationTrendConfig) -> None:
        super().__init__(config)
        if int(config.fast_length) >= int(config.slow_length):
            raise ValueError("fast_length must be less than slow_length")
        if int(config.macd_fast_length) >= int(config.macd_slow_length):
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if int(config.obv_fast_length) >= int(config.obv_slow_length):
            raise ValueError("obv_fast_length must be less than obv_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = _Ema(int(config.fast_length))
        self._slow_ema = _Ema(int(config.slow_length))
        self._macd_fast = _Ema(int(config.macd_fast_length))
        self._macd_slow = _Ema(int(config.macd_slow_length))
        self._macd_signal = _Ema(int(config.macd_signal_length))
        self._obv_fast = _Ema(int(config.obv_fast_length))
        self._obv_slow = _Ema(int(config.obv_slow_length))
        self._volume_sma = _Sma(int(config.volume_ma_length))
        self._average_gain = _Rma(int(config.rsi_length))
        self._average_loss = _Rma(int(config.rsi_length))
        self._atr = _Rma(int(config.atr_length))
        self._previous_close: float | None = None
        self._obv = 0.0
        self._previous_fast_ema: float | None = None
        self._previous_slow_ema: float | None = None
        self._previous_macd: float | None = None
        self._previous_macd_signal: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._protective_level_hit(bar, is_long) or self._stop_hit(bar, is_long=is_long)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                self._advance(bar)
                return
            is_long = is_short = False

        signal = self._advance(bar)
        if signal is None:
            return
        long_signal, short_signal, atr = signal

        if is_long:
            self._set_protective_levels(OrderSide.BUY, bar, atr)
        elif is_short:
            self._set_protective_levels(OrderSide.SELL, bar, atr)

        if self._has_pending_orders():
            return
        if long_signal and not is_long:
            self._prepare_entry(OrderSide.BUY, bar.close.as_double(), bar, atr, is_short)
        elif short_signal and not is_short:
            self._prepare_entry(OrderSide.SELL, bar.close.as_double(), bar, atr, is_long)

    def _advance(self, bar: Bar) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        previous_close = self._previous_close

        fast_ema = self._fast_ema.update(close)
        slow_ema = self._slow_ema.update(close)
        macd_fast = self._macd_fast.update(close)
        macd_slow = self._macd_slow.update(close)
        macd = macd_fast - macd_slow if macd_fast is not None and macd_slow is not None else None
        macd_signal = self._macd_signal.update(macd) if macd is not None else None

        if previous_close is not None:
            change = close - previous_close
            gain = self._average_gain.update(max(change, 0.0))
            loss = self._average_loss.update(max(-change, 0.0))
            if close > previous_close:
                self._obv += volume
            elif close < previous_close:
                self._obv -= volume
            true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        else:
            gain = loss = None
            true_range = high - low
        self._previous_close = close

        atr = self._atr.update(true_range)
        volume_average = self._volume_sma.update(volume)
        obv_fast = self._obv_fast.update(self._obv)
        obv_slow = self._obv_slow.update(self._obv)
        rsi = None
        if gain is not None and loss is not None:
            rsi = 100.0 if loss == 0.0 else 100.0 - 100.0 / (1.0 + gain / loss)

        ready = all(
            value is not None
            for value in (fast_ema, slow_ema, macd, macd_signal, volume_average, obv_fast, obv_slow, rsi, atr)
        )
        if not ready:
            if fast_ema is not None and slow_ema is not None:
                self._previous_fast_ema, self._previous_slow_ema = fast_ema, slow_ema
            if macd is not None and macd_signal is not None:
                self._previous_macd, self._previous_macd_signal = macd, macd_signal
            return None

        bullish_trend = crossed_above(self._previous_fast_ema, self._previous_slow_ema, fast_ema, slow_ema)
        bearish_trend = crossed_below(self._previous_fast_ema, self._previous_slow_ema, fast_ema, slow_ema)
        bullish_macd = crossed_above(self._previous_macd, self._previous_macd_signal, macd, macd_signal)
        bearish_macd = crossed_below(self._previous_macd, self._previous_macd_signal, macd, macd_signal)
        self._previous_fast_ema, self._previous_slow_ema = fast_ema, slow_ema
        self._previous_macd, self._previous_macd_signal = macd, macd_signal
        long_signal, short_signal = confirmed_signal(
            bullish_trend,
            bearish_trend,
            rsi,
            bullish_macd,
            bearish_macd,
            volume,
            volume_average,
            float(self.config.volume_multiplier),
            obv_fast > obv_slow,
        )
        return long_signal, short_signal, atr

    def _protective_level_hit(self, bar: Bar, is_long: bool) -> bool:
        if self._stop_price is None or self._target_price is None:
            return False
        if is_long:
            return bar.low.as_double() <= self._stop_price or bar.high.as_double() >= self._target_price
        return bar.high.as_double() >= self._stop_price or bar.low.as_double() <= self._target_price

    def _set_protective_levels(self, side: OrderSide, bar: Bar, atr: float) -> None:
        distance = float(self.config.atr_multiplier) * atr
        if side == OrderSide.BUY:
            self._stop_price = bar.low.as_double() - distance
            self._target_price = bar.close.as_double() + distance * float(self.config.risk_reward)
        else:
            self._stop_price = bar.high.as_double() + distance
            self._target_price = bar.close.as_double() - distance * float(self.config.risk_reward)

    def _prepare_entry(self, side: OrderSide, price: float, bar: Bar, atr: float, reversing: bool) -> None:
        self._set_protective_levels(side, bar, atr)
        if reversing:
            self._pending_reversal = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        else:
            self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._pending_reversal is None:
            return
        side, price = self._pending_reversal
        self._pending_reversal = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        self._stop_price = None
        self._target_price = None
        return False

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for indicator in (
            self._fast_ema,
            self._slow_ema,
            self._macd_fast,
            self._macd_slow,
            self._macd_signal,
            self._obv_fast,
            self._obv_slow,
            self._volume_sma,
            self._average_gain,
            self._average_loss,
            self._atr,
        ):
            indicator.reset()
        self._previous_close = None
        self._obv = 0.0
        self._previous_fast_ema = None
        self._previous_slow_ema = None
        self._previous_macd = None
        self._previous_macd_signal = None
        self._stop_price = None
        self._target_price = None
        self._pending_reversal = None
        self._exit_pending = False
