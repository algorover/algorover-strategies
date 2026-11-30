from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class Rma:
    """Calculate Pine-style Wilder moving averages with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class Ema:
    """Calculate Pine-style EMA values with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value


class MacdLine:
    """Track the MACD line; the source does not use its signal or histogram."""

    def __init__(self, fast_period: int, slow_period: int) -> None:
        self._fast = Ema(fast_period)
        self._slow = Ema(slow_period)
        self.value: float | None = None
        self.previous: float | None = None

    def update(self, close: float) -> None:
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        if fast is None or slow is None:
            return
        self.previous = self.value
        self.value = fast - slow


@dataclass(frozen=True)
class DailySignalInputs:
    """Contain the completed indicator values used by one daily decision."""

    macd_5: float
    previous_macd_5: float
    macd_15: float
    previous_macd_15: float
    macd_60: float
    previous_macd_60: float
    rsi: float
    adx: float
    stochastic_k: float
    stochastic_d: float
    lower_band: float
    previous_lower_band: float
    close: float
    ema_5: float


def source_signals(values: DailySignalInputs) -> tuple[bool, bool]:
    """Return the Pine short entry and later long entry conditions."""
    short_condition = (
        values.macd_5 < values.previous_macd_5
        and values.macd_15 < values.previous_macd_15
        and values.macd_60 <= values.previous_macd_60
        and values.rsi < 40.0
        and values.adx >= 12.0
        and values.stochastic_k < values.stochastic_d
        and values.lower_band < values.previous_lower_band
    )
    long_condition = values.close > values.ema_5
    return short_condition, long_condition


def desired_order_side(short_condition: bool, long_condition: bool) -> OrderSide | None:
    """Return the final side after Pine evaluates its two entry statements."""
    if long_condition:
        return OrderSide.BUY
    if short_condition:
        return OrderSide.SELL
    return None


STRATEGY_SLUG = "intraday-single-candle-indicator-combo-short-term-trading-strategy"


class IntradaySingleCandleIndicatorComboShortTermTradingConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0011


class IntradaySingleCandleIndicatorComboShortTermTradingStrategy(Strategy):
    """Trade daily signals using the last completed 5, 15, and 60 minute MACD values.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the fixed one-unit ``trade_size``). An opposite
    signal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    daily bar breaches that percentage from the actual average entry price
    (``avg_px_open``, so it survives a restart), then latches (cancel open orders, keep
    closing) until flat with nothing pending. A net position without a strategy
    position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: IntradaySingleCandleIndicatorComboShortTermTradingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        instrument = str(config.instrument_id)
        self.signal_bar_type = config.bar_type
        self.macd_bar_types = {
            BarType.from_str(f"{instrument}-5-MINUTE-LAST-EXTERNAL"): MacdLine(12, 26),
            BarType.from_str(f"{instrument}-15-MINUTE-LAST-EXTERNAL"): MacdLine(12, 26),
            BarType.from_str(f"{instrument}-1-HOUR-LAST-EXTERNAL"): MacdLine(12, 26),
        }
        self._ema_5 = Ema(5)
        self._rsi_gain = Rma(14)
        self._rsi_loss = Rma(14)
        self._dm_plus = Rma(14)
        self._dm_minus = Rma(14)
        self._true_range = Rma(14)
        self._adx = Rma(14)
        self._previous_close: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._closes: deque[float] = deque(maxlen=20)
        self._highs: deque[float] = deque(maxlen=int(config.stochastic_length))
        self._lows: deque[float] = deque(maxlen=int(config.stochastic_length))
        self._raw_stochastic: deque[float] = deque(maxlen=int(config.smooth_k))
        self._smoothed_k: deque[float] = deque(maxlen=int(config.smooth_d))
        self._previous_lower_band: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in (*self.macd_bar_types, self.signal_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        macd = self.macd_bar_types.get(bar.bar_type)
        if macd is not None:
            macd.update(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        side = self._advance_daily(bar)
        if not trade or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None or self._has_pending_orders():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_daily(self, bar: Bar) -> OrderSide | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_high = self._previous_high
        previous_low = self._previous_low

        ema_5 = self._ema_5.update(close)
        rsi = self._update_rsi(close, previous_close)
        adx = self._update_adx(high, low, close, previous_high, previous_low, previous_close)
        stochastic = self._update_stochastic(high, low, close)
        lower_band = self._update_lower_band(close)
        macd_values = list(self.macd_bar_types.values())

        short_condition = False
        if (
            ema_5 is not None
            and rsi is not None
            and adx is not None
            and stochastic is not None
            and lower_band is not None
            and self._previous_lower_band is not None
            and all(item.value is not None and item.previous is not None for item in macd_values)
        ):
            inputs = DailySignalInputs(
                macd_5=float(macd_values[0].value),
                previous_macd_5=float(macd_values[0].previous),
                macd_15=float(macd_values[1].value),
                previous_macd_15=float(macd_values[1].previous),
                macd_60=float(macd_values[2].value),
                previous_macd_60=float(macd_values[2].previous),
                rsi=rsi,
                adx=adx,
                stochastic_k=stochastic[0],
                stochastic_d=stochastic[1],
                lower_band=lower_band,
                previous_lower_band=self._previous_lower_band,
                close=close,
                ema_5=ema_5,
            )
            short_condition, _ = source_signals(inputs)

        # The later Pine entry only depends on the five-period EMA.
        long_condition = ema_5 is not None and close > ema_5
        side = desired_order_side(short_condition, long_condition)

        if lower_band is not None:
            self._previous_lower_band = lower_band
        self._previous_close = close
        self._previous_high = high
        self._previous_low = low
        return side

    def _update_rsi(self, close: float, previous_close: float | None) -> float | None:
        if previous_close is None:
            return None
        change = close - previous_close
        average_gain = self._rsi_gain.update(max(change, 0.0))
        average_loss = self._rsi_loss.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    def _update_adx(
        self,
        high: float,
        low: float,
        close: float,
        previous_high: float | None,
        previous_low: float | None,
        previous_close: float | None,
    ) -> float | None:
        if previous_high is None or previous_low is None or previous_close is None:
            return None
        up = high - previous_high
        down = previous_low - low
        plus = up if up > down and up > 0.0 else 0.0
        minus = down if down > up and down > 0.0 else 0.0
        true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        smoothed_plus = self._dm_plus.update(plus)
        smoothed_minus = self._dm_minus.update(minus)
        smoothed_range = self._true_range.update(true_range)
        if smoothed_plus is None or smoothed_minus is None or smoothed_range in (None, 0.0):
            return None
        plus_di = 100.0 * smoothed_plus / smoothed_range
        minus_di = 100.0 * smoothed_minus / smoothed_range
        denominator = plus_di + minus_di
        dx = 0.0 if denominator == 0.0 else 100.0 * abs(plus_di - minus_di) / denominator
        return self._adx.update(dx)

    def _update_stochastic(self, high: float, low: float, close: float) -> tuple[float, float] | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < int(self.config.stochastic_length):
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_stochastic.append(raw)
        if len(self._raw_stochastic) < int(self.config.smooth_k):
            return None
        k = sum(self._raw_stochastic) / len(self._raw_stochastic)
        self._smoothed_k.append(k)
        if len(self._smoothed_k) < int(self.config.smooth_d):
            return None
        return k, sum(self._smoothed_k) / len(self._smoothed_k)

    def _update_lower_band(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < 20:
            return None
        middle = sum(self._closes) / len(self._closes)
        variance = sum((value - middle) ** 2 for value in self._closes) / len(self._closes)
        return middle - 2.0 * sqrt(variance)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        for bar_type in (*self.macd_bar_types, self.signal_bar_type):
            self.unsubscribe_bars(bar_type)
